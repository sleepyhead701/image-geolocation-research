"""Frozen three-seed LoRA672 + original rerank, on an independent OSV test.

No optimizer, training, validation split, tau/lambda selection, or label-based
candidate restriction. Deep overlap screening finishes before test scoring.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from .cache import canonical_hash
from .external_geometry import geometric_match, prepared_image
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages, collate_images
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, restore_adapters
from .streetclip_extensions import SEEDS, summarize_results
from .streetclip_linear_la_rerank import separate_output
from .streetclip_lora_rerank import encoder_preflight, paired_changes
from .streetclip_lora_xai import relocate
from .streetclip_rerank import local_scores, rerank, evaluate
from .streetclip_views import clip_views, overlapping_tiles, encode_e2_tiles
from .streetclip_xai_rerank import verify_sources, load_heads


class ExternalImages(RawImages):
    def __init__(self, root, rows, policy):
        super().__init__(root, rows)
        self.policy=policy

    def __getitem__(self, index):
        image,idx=super().__getitem__(index)
        return prepared_image(image,ui_masks=self.policy=='fixed-ui-plus-footer'),idx


def load_external(prepared, original_labels):
    proof=load_json(prepared/'complete.json')
    for name,sha in proof['sha256'].items():
        if file_sha256(prepared/name)!=sha:
            raise ValueError('External prepared source changed: '+name)
    labels=load_json(prepared/'labels.json')
    if labels!=original_labels or len(labels)!=124:
        raise ValueError('Do not remap or reduce the original 124 output classes')
    rows=read_csv(prepared/'manifest.csv')
    seen=set()
    for row in rows:
        path=Path(row['relative_path'])
        if path.is_absolute() or '..' in path.parts or row['id'] in seen or row['split']!='test':
            raise ValueError('Invalid external manifest path/ID/split')
        if labels[int(row['label_id'])]!=row['label']:
            raise ValueError('Country labels differ from the original trained label order')
        seen.add(row['id'])
    if len(rows)!=proof['kept_images']:
        raise ValueError('External image coverage changed')
    return rows,proof


@torch.inference_mode()
def global_audit_cache(directory, rows, data_root, model, processor, device, spec, policy):
    directory.mkdir(parents=True,exist_ok=True)
    fingerprint=canonical_hash(spec)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:
        raise ValueError('Overlap audit model or preprocessing changed')
    atomic_json(directory/'spec.json',spec)
    path=directory/'global.npy'
    if (directory/'complete.json').exists():
        result=load_json(directory/'complete.json')
        if result['fingerprint']!=fingerprint or file_sha256(path)!=result['sha256']:
            raise ValueError('Overlap feature cache changed')
        return result
    marker=directory/'progress.json'
    progress=load_json(marker) if marker.exists() else {'completed':0,'fingerprint':fingerprint}
    if progress['fingerprint']!=fingerprint or not 0<=progress['completed']<=len(rows):
        raise ValueError('Overlap cache resume mismatch')
    done=progress['completed']
    values=np.load(path,mmap_mode='r+') if path.exists() else None
    if done and values is None:
        raise ValueError('Committed overlap cache array is missing')
    loader=DataLoader(Subset(ExternalImages(data_root,rows,policy),range(done,len(rows))),
                      batch_size=8,shuffle=False,num_workers=4,collate_fn=collate_images)
    for step,(images,indices) in enumerate(loader):
        if indices!=list(range(done,done+len(images))):
            raise ValueError('Overlap image ordering changed')
        gx=clip_views(images,model,processor,device,(672,294)).cpu().numpy()
        if not np.isfinite(gx).all():raise ValueError('Invalid overlap features')
        if values is None:
            values=np.lib.format.open_memmap(path,mode='w+',dtype='float32',shape=(len(rows),gx.shape[-1]))
        values[done:done+len(images)]=gx
        values.flush();done+=len(images)
        atomic_json(marker,{'completed':done,'fingerprint':fingerprint})
        if step==0 or (step+1)%100==0 or done==len(rows):
            print(json.dumps({'stage':'overlap_global_features','completed':done,'total':len(rows)}),flush=True)
    if done!=len(rows):raise ValueError('Incomplete overlap features')
    result={'fingerprint':fingerprint,'images':done,'sha256':file_sha256(path)}
    atomic_json(directory/'complete.json',result)
    return result


@torch.inference_mode()
def geometric_screen(directory, query_cache, old_cache, rows, old_rows, data_root, old_root, device, spec):
    directory.mkdir(parents=True,exist_ok=True)
    complete=directory/'complete.json'
    if complete.exists():
        previous=load_json(complete)
        if previous['spec']!=spec or previous['evidence_sha256']!=file_sha256(directory/'candidates.json'):
            raise ValueError('Geometric overlap screening changed')
        return set(previous['excluded_ids'])
    query=np.load(query_cache/'global.npy',mmap_mode='r')
    reference=np.load(old_cache/'global.npy',mmap_mode='r')
    if len(reference)!=len(old_rows) or len(query)!=len(rows):
        raise ValueError('Overlap cache row mapping differs')
    bank=torch.from_numpy(reference.copy()).to(device,dtype=torch.float16)
    evidence=[];excluded=set()
    for start in range(0,len(rows),256):
        features=torch.from_numpy(query[start:start+256].copy()).to(device,dtype=torch.float16)
        scores,ids=(features@bank.T).topk(5,dim=1)
        for offset,(values,candidates) in enumerate(zip(scores.float().cpu().tolist(),ids.cpu().tolist())):
            row=rows[start+offset]
            for value,index in zip(values,candidates):
                if value<.98:continue
                old=old_rows[index]
                result=geometric_match(data_root/row['relative_path'],old_root/old['relative_path'])
                evidence.append({'id':row['id'],'old_relative_path':old['relative_path'],
                                 'cosine_similarity':value,**result})
                if result['confirmed']:
                    excluded.add(row['id']);break
        if start%5120==0:
            print(json.dumps({'stage':'geometric_overlap','completed':min(start+256,len(rows)),
                              'total':len(rows),'excluded':len(excluded)}),flush=True)
    del bank
    atomic_json(directory/'candidates.json',evidence)
    atomic_json(complete,{'spec':spec,'candidate_pairs':len(evidence),'excluded_ids':sorted(excluded),
                        'evidence_sha256':file_sha256(directory/'candidates.json')})
    return excluded


def load_journal(path, rows):
    """A complete JSONL line is the commit record; truncate a torn final line."""
    records=[]
    if not path.exists():return records
    with path.open('r+b') as handle:
        while True:
            offset=handle.tell()
            line=handle.readline()
            if not line:break
            if not line.endswith(b'\n'):
                handle.seek(offset);handle.truncate();break
            record=json.loads(line)
            index=len(records)
            if index>=len(rows) or record['relative_path']!=rows[index]['relative_path']:
                raise ValueError('Prediction journal belongs to a different dataset/order')
            for key in ('global_ids','rerank_ids'):
                if len(record[key])!=5 or len(set(record[key]))!=5:
                    raise ValueError('Invalid saved Top5 IDs')
            if sorted(record['global_ids'])!=sorted(record['rerank_ids']):
                raise ValueError('Saved reranker expanded the global candidate pool')
            records.append(record)
    return records


@torch.inference_mode()
def predict_seed(directory, rows, data_root, model, processor, global_head, local_head, weight,
                 device, spec, policy):
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:
        raise ValueError('External evaluation changed; use another output directory')
    atomic_json(directory/'spec.json',spec)
    journal=directory/'predictions.jsonl'
    predictions=load_journal(journal,rows)
    done=len(predictions)
    loader=DataLoader(Subset(ExternalImages(data_root,rows,policy),range(done,len(rows))),
                      batch_size=8,shuffle=False,num_workers=4,collate_fn=collate_images)
    with journal.open('ab') as handle:
        for step,(images,indices) in enumerate(loader):
            if indices!=list(range(done,done+len(images))):
                raise ValueError('External prediction ordering changed')
            gx=clip_views(images,model,processor,device,(672,294))
            # Images were redacted/masked in their original frame before cropping.
            crops=[tile for image in images for tile in overlapping_tiles(image)]
            cx=torch.cat([clip_views(crops[i:i+16],model,processor,device,336)
                          for i in range(0,len(crops),16)]).reshape(len(images),4,-1)
            base=global_head(gx)
            before,bscores=rerank(base,None,0.)
            after,ascores=rerank(base,local_scores(local_head,cx,'classwise'),weight)
            if not torch.equal(before.sort(1).values,after.sort(1).values):
                raise ValueError('External rerank changed Top5 candidates')
            for i,b,a,bs,ass in zip(indices,before.tolist(),after.tolist(),bscores.tolist(),ascores.tolist()):
                record={'relative_path':rows[i]['relative_path'],'global_ids':b,'rerank_ids':a,
                        'global_scores':bs,'rerank_scores':ass}
                handle.write((json.dumps(record,allow_nan=False)+'\n').encode('utf8'))
                predictions.append(record)
            handle.flush();os.fsync(handle.fileno());done+=len(images)
            if step==0 or (step+1)%100==0 or done==len(rows):
                print(json.dumps({'stage':'external_predict','seed':spec['seed'],'completed':done,'total':len(rows)}),flush=True)
    if len(predictions)!=len(rows):raise ValueError('External predictions incomplete')
    return predictions


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','prepared','data','old-prepared','suite','adapted','models-root','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--policy',choices=['fixed-ui-plus-footer','footer-only'],default='fixed-ui-plus-footer')
    args=parser.parse_args();args.root=args.root.resolve()
    for name in ('prepared','data','old_prepared','suite','adapted','models_root','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    separate_output(args.output,[args.prepared,args.data,args.old_prepared,args.suite,args.adapted,args.models_root])
    if not torch.cuda.is_available():raise RuntimeError('Request an evaluation-only Slurm GPU')
    device=torch.device('cuda');torch.set_num_threads(2)
    labels,old_rows,support,old_dataset=load_prepared(args.old_prepared)
    source_proof=verify_sources(args.adapted,args.suite,labels,old_rows,old_dataset)
    original_rows,external=load_external(args.prepared,labels)
    if external['plan']['old_manifest_sha256']!=old_dataset['manifest_sha256']:
        raise ValueError('External dedup was checked against a different original dataset')
    from . import external_geometry,external_dedup,streetclip_views
    sources={p.name:file_sha256(p) for p in [Path(__file__),Path(external_geometry.__file__),
                  Path(external_dedup.__file__),Path(streetclip_views.__file__)]}
    plan={'old_manifest_sha256':old_dataset['manifest_sha256'],'external_prepared_sha256':file_sha256(args.prepared/'complete.json'),
          'model_inputs':source_proof,'sources':sources,'seeds':list(SEEDS),'policy':args.policy,
          'repo_revision':external['plan']['revision'],'frozen_reference_job':'23357','frozen_reference_macro_f1':.6431823491865656,
          'evaluation_only':True,'training':False,'external_validation_or_selection':False,'output_classes':124,
          'geotag_redaction':'Bottom 14/224 of original image height, BEFORE global/crops',
          'geometric_audit':{'seed':406,'cosine_min':.98,'neighbors':5,'sift_ratio':.7,'min_matches':40,
                             'min_inliers':30,'min_inlier_ratio':.7,'min_both_image_coverage':.25,'max_median_error':2.},
          'cohorts':'Original 124-class unique-image-count groups; never regroup by OSV image frequency',
          'limitations':external['plan']['limitations']}
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'experiment.json').exists() and load_json(args.output/'experiment.json')!=plan:
        raise ValueError('External experiment plan changed')
    atomic_json(args.output/'experiment.json',plan)
    if (args.output/'complete.json').exists():return
    pretrained=download_model('streetclip',args.models_root)
    weights=load_json(pretrained/'verified_weights.json')
    final_rows=None;results={'external_global':[],'external_rerank':[]};paired=[]
    for seed in SEEDS:
        global_head,local_head,state,selection=load_heads(args.suite,args.adapted,seed,labels,device)
        old_meta=load_json(args.adapted/f'features/seed_{seed}/complete.json')
        if weights!=old_meta['spec']['pretrained_weights']:
            raise ValueError('Pretrained weights differ from the trained LoRA model')
        model,processor=load_encoder('streetclip',pretrained,device)
        attach_lora(model,state['spec']['config']);restore_adapters(model,state['adapters'])
        model.eval().requires_grad_(False)
        seed_out=args.output/f'seed_{seed}'
        seed_out.mkdir(parents=True,exist_ok=True)
        preflight=encoder_preflight(model,processor,global_head,old_rows,args.root/'data/compressed_dataset',
            device,labels,args.suite/f'lora/seed_{seed}/validation/predictions.csv')
        atomic_json(seed_out/'old_encoder_replay.json',preflight)
        if seed==SEEDS[0]:
            audit=args.output/'overlap_audit'
            spec={'plan':plan,'paths_sha256':canonical_hash([r['relative_path'] for r in original_rows]),
                  'adapter_sha256':source_proof[str(seed)]['adapter_sha256']}
            meta=global_audit_cache(audit/'features',original_rows,args.data,model,processor,device,spec,args.policy)
            excluded=geometric_screen(audit/'geometry',audit/'features',args.adapted/f'features/seed_{seed}',
                original_rows,old_rows,args.data,args.root/'data/compressed_dataset',device,{'spec':spec,'features':meta})
            final_rows=[r for r in original_rows if r['id'] not in excluded]
            if not final_rows:raise ValueError('No independent external images remain')
            save_csv(args.output/'external_final_manifest.csv',final_rows,list(final_rows[0]))
            atomic_json(args.output/'external_final_coverage.json',{'images':len(final_rows),'labels':len({r['label'] for r in final_rows}),
                'excluded_by_geometry':len(excluded),'country_counts':dict(Counter(r['label'] for r in final_rows)),
                'final_manifest_sha256':file_sha256(args.output/'external_final_manifest.csv'),
                'sealed_before_any_test_scoring':True})
        spec={'seed':seed,'plan':plan,'manifest_sha256':file_sha256(args.output/'external_final_manifest.csv'),
              'original_lambda':selection['weight'],'local_sha256':source_proof[str(seed)]['local_sha256']}
        predictions=predict_seed(seed_out,final_rows,args.data,model,processor,global_head,local_head,selection['weight'],
                                 device,spec,args.policy)
        # Only AFTER prediction do ground-truth country IDs enter metric code.
        y=torch.tensor([int(r['label_id']) for r in final_rows],device=device)
        ids_by_variant={}
        for variant,prefix in [('external_global','global'),('external_rerank','rerank')]:
            ids=torch.tensor([r[prefix+'_ids'] for r in predictions],device=device)
            scores=torch.tensor([r[prefix+'_scores'] for r in predictions],device=device)
            metric=evaluate(seed_out/variant,ids,scores,y,final_rows,labels,support,spec['manifest_sha256'],seed)
            metric.update(variant=variant,evaluation_only=True,policy=args.policy,
                          original_adapter_sha256=source_proof[str(seed)]['adapter_sha256'],
                          original_local_sha256=source_proof[str(seed)]['local_sha256'],original_lambda=selection['weight'])
            atomic_json(seed_out/variant/'metrics.json',metric)
            results[variant].append(metric);ids_by_variant[variant]=ids
        paired.extend(paired_changes(ids_by_variant['external_global'],ids_by_variant['external_rerank'],y,support,seed))
        del model,processor,global_head,local_head,state,y,predictions,ids_by_variant,ids,scores
        torch.cuda.empty_cache()
    summary=[summarize_results(variant,metrics) for variant,metrics in results.items()]
    save_csv(args.output/'test_mean_std.csv',summary,list(summary[0]))
    save_csv(args.output/'global_vs_rerank_paired.csv',paired,list(paired[0]))
    if verify_sources(args.adapted,args.suite,labels,old_rows,old_dataset)!=source_proof:
        raise ValueError('An original model/checkpoint/cache changed')
    atomic_json(args.output/'complete.json',{'plan':plan,'results':summary,'trained_any_parameters':False,
                'original_inputs_unchanged':True,'external_manifest_sealed_before_scoring':True})
    print(json.dumps({'stage':'external_evaluation_complete','results':summary}),flush=True)


if __name__=='__main__':
    main()
