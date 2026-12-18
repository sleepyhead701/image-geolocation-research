"""Frozen 65.29% full-train model plus one validation-selected dense head."""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import signal
from statistics import mean
import tempfile

import numpy as np
import torch

from geobaseline.io import file_sha256,load_json,save_csv
from .cache import canonical_hash
from .durable_json import atomic_json
from .foundation_backbones import download_model,load_encoder
from .foundation_train import CountryHead
from .fulltrain_dense_features import MODES,build_cache
from .geobench_train import verify_split,MANIFEST
from .lt_soups_math import apply_deltas,atomic_checkpoint
from .streetclip_extensions import summarize_results
from .streetclip_lora_rerank import fit_reranker,split_cache,verify_replay
from .streetclip_rerank import evaluate,local_scores,rerank,rank_report
from .streetclip_xai_rerank import lock_candidates

VERSION='fulltrain6529-frozen-dense-head-v1'
SEEDS=(406,407,408)
FIELDS=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')


def verify_base(config,rows,labels):
    """Hash immutable old checkpoints, cached views and reference predictions."""
    base=Path(config['base_run']);proof={}
    done=load_json(base/'ablation_complete.json')
    if done['kind']!='full_train' or not done['all_three_seeds_complete']:
        raise ValueError('Use the completed three-seed single-full-train control')
    if not all(done['single_model_identity_checks'][str(s)]['identity_verified'] for s in SEEDS):
        raise ValueError('Full-train identity verification missing')
    for seed in SEEDS:
        directory=base/f'seed_{seed}';expected=config['expected_inputs'][str(seed)]
        checked={}
        for relative,wanted in expected.items():
            p=directory/relative
            if not p.resolve().is_relative_to(directory.resolve()):raise ValueError('Invalid protected input path')
            actual=file_sha256(p)
            if actual!=wanted:raise ValueError('Full-train source checksum changed: '+str(p))
            checked[relative]=actual
        cache=directory/'features'
        if load_json(cache/'paths.json')!=[r['relative_path'] for r in rows]:raise ValueError('Full-train cache paths changed')
        for name,shape in [('global.npy',(len(rows),768)),('crops.npy',(len(rows),4,768))]:
            a=np.load(cache/name,mmap_mode='r')
            if a.shape!=shape or a.dtype!=np.float32:raise ValueError('Full-train feature shape changed')
        metric=load_json(directory/'ltsoups_rerank/test/metrics.json')
        if metric['manifest_sha256']!=MANIFEST or metric['samples']!=7504:raise ValueError('Full-train test protocol differs')
        proof[str(seed)]=checked
    scores=[load_json(base/f'seed_{s}/ltsoups_rerank/test/metrics.json')['macro_f1_supported'] for s in SEEDS]
    if abs(mean(scores)-.6528757056427338)>1e-12:raise ValueError('Reference is not the verified 65.29% model')
    return proof


def load_heads(base,seed,labels,device):
    state=torch.load(base/f'seed_{seed}/inference.pt',map_location='cpu',weights_only=True)
    if state['labels']!=labels or state['manifest_sha256']!=MANIFEST or state['size']!=[672,294]:
        raise ValueError('Wrong full-train inference bundle')
    head=CountryHead(768,len(labels),scale=state['scale']).to(device)
    local=CountryHead(768,len(labels),scale=state['scale']).to(device)
    head.load_state_dict(state['head']);local.load_state_dict(state['local_head'])
    return head.eval().requires_grad_(False),local.eval().requires_grad_(False),state


def split_features(config,output,cache_root,seed,split,rows,model,processor,head,device,proof,mode):
    indices=[i for i,r in enumerate(rows) if r['split']==split]
    selected=[rows[i] for i in indices]
    original=np.load(Path(config['base_run'])/f'seed_{seed}/features/global.npy',mmap_mode='r')[indices]
    spec={'version':VERSION,'mode':mode,'seed':seed,'split':split,'manifest_sha256':MANIFEST,
          'paths_sha256':canonical_hash([r['relative_path'] for r in selected]),
          'base_checkpoint_sha256':proof[str(seed)]['inference.pt'],
          'base_global_features_sha256':proof[str(seed)]['features/global.npy'],
          'source_snapshot_sha256':config['source_snapshot_sha256'],
          'candidate_targets':'Original global predicted Top5 only; no ground-truth cue/attribution targets'}
    meta=build_cache(cache_root/f'seed_{seed}/features/{split}',selected,Path(config['root'])/'data/compressed_dataset',
                     model,processor,head,device,spec,original,batch_size=config['batch_size'],workers=config['workers'])
    retained=output/f'seed_{seed}/feature_manifests';retained.mkdir(parents=True,exist_ok=True)
    atomic_json(retained/(split+'.json'),dict(meta,storage='Ephemeral node-local cache; retained hashes, no numerical conversion'))
    return meta


def make_encoder(config,state,native,device):
    if load_json(native/'verified_weights.json')!=state['native_weights']:raise ValueError('Pinned pretrained weights differ')
    model,processor=load_encoder('streetclip',native,device)
    apply_deltas(model,state['deltas'])
    return model,processor


def base_scores(base,seed,split,rows,head,local,state,device):
    gx,crops,y,records=split_cache(base/f'seed_{seed}/features',rows,device,split)
    with torch.no_grad():
        global_logits=head(gx)
        full=global_logits+state['lambda']*local_scores(local,crops,'classwise')
        locked=lock_candidates(full,global_logits)
    del gx,crops
    return full,locked,global_logits,y,records


def dense_tensor(output,seed,split,device):
    return torch.from_numpy(np.load(output/f'seed_{seed}/features/{split}/dense.npy',mmap_mode='r').copy()).to(device)


def validation_choice(groups):
    """Only validation rows enter this cross-mode choice. Baseline wins ties."""
    order={'baseline_fulltrain6529':0,'fulltrain_uniform_dense':1,'fulltrain_xai_dense':2}
    if any(len(v)!=3 or {r['seed'] for r in v}!=set(SEEDS) for v in groups.values()):
        raise ValueError('Require all three validation seeds')
    table=[{'variant':k,'val_macro_f1_mean':mean(r['val_macro_f1'] for r in v),
            'val_top1_mean':mean(r['val_top1'] for r in v)} for k,v in groups.items()]
    best=max(table,key=lambda r:(r['val_macro_f1_mean'],r['val_top1_mean'],-order[r['variant']]))
    return {'chosen_variant':best['variant'],'candidates':table,'test_used_for_selection':False}


def run(config,mode,cache_root):
    root=Path(config['root']).resolve();base=Path(config['base_run']);output=Path(config['output_root'])/mode
    for name in ('base_run','prepared','models_root','output_root'):
        if not Path(config[name]).resolve().is_relative_to(root):raise ValueError('Path outside project root')
    if output.resolve().is_relative_to(base.resolve()) or base.resolve().is_relative_to(output.resolve()):
        raise ValueError('New output must be separate from baseline')
    labels,rows,support,dataset=verify_split(Path(config['prepared']))
    proof=verify_base(config,rows,labels)
    output.mkdir(parents=True,exist_ok=True)
    plan={'version':VERSION,'mode':mode,'config':config,'protected_base':proof,
          'baseline_retraining':False,'trainable':'One new cosine auxiliary head per seed only',
          'epochs':60,'tau':.5,'lambda_grid':[0,.125,.25,.5,.75,1,1.5],
          'selection':'Epoch/lambda on validation; all three seeds sealed before new test extraction/evaluation',
          'candidate_pool':'Frozen 65.29% encoder global Top5, unchanged',
          'unmodified':'Full-train encoder, global head, four-crop reranker, existing cached views and old results'}
    if (output/'experiment.json').exists() and load_json(output/'experiment.json')!=plan:raise ValueError('Dense experiment changed')
    atomic_json(output/'experiment.json',plan)
    if (output/'complete.json').exists():return load_json(output/'complete.json')
    if not torch.cuda.is_available():raise RuntimeError('Run on exactly one Slurm allocated MIG GPU')
    if torch.cuda.device_count()!=1:raise RuntimeError('Exactly one visible GPU is required')
    torch.set_num_threads(2);device=torch.device('cuda')
    native=download_model('streetclip',Path(config['models_root']))
    validation={'baseline_fulltrain6529':[],f'fulltrain_{mode}':[]}
    for seed in SEEDS:
        head,local,state=load_heads(base,seed,labels,device)
        model,processor=make_encoder(config,state,native,device)
        for split in ('train','val'):split_features(config,output,cache_root,seed,split,rows,model,processor,head,device,proof,mode)
        del model,processor;torch.cuda.empty_cache()
        full,_,_,y,_=base_scores(base,seed,'train',rows,head,local,state,device)
        _,locked,_,vy,_=base_scores(base,seed,'val',rows,head,local,state,device)
        x=dense_tensor(cache_root,seed,'train',device);vx=dense_tensor(cache_root,seed,'val',device)
        ref=rank_report(locked.topk(5,1).indices,vy,labels,support)[0]
        validation['baseline_fulltrain6529'].append({'seed':seed,'val_macro_f1':ref['macro_f1_supported'],'val_top1':ref['top1_accuracy']})
        selected=fit_reranker(output/f'seed_{seed}/auxiliary',seed,(x,y,full),(vx,vy,locked),labels,support,device,
            {'base_checkpoint_sha256':proof[str(seed)]['inference.pt'],'mode':mode,'plan_sha256':canonical_hash(plan)})
        validation[f'fulltrain_{mode}'].append({'seed':seed,'epoch':selected['epoch'],'weight':selected['weight'],
            'val_macro_f1':selected['val_macro_f1'],'val_top1':selected['val_top1']})
        atomic_json(output/f'seed_{seed}/selection_sealed_before_test.json',selected)
        del head,local,state,full,locked,y,vy,x,vx;torch.cuda.empty_cache()
    atomic_json(output/'validation_summary.json',{'groups':validation,'selection':validation_choice(validation)})
    seals={str(s):file_sha256(output/f'seed_{s}/selection_sealed_before_test.json') for s in SEEDS}
    atomic_json(output/'all_seeds_sealed_before_test.json',{'seals':seals,'test_used_for_selection':False})
    if mode=='xai_dense':
        uniform=load_json(Path(config['output_root'])/'uniform_dense/validation_summary.json')
        groups={**validation,'fulltrain_uniform_dense':uniform['groups']['fulltrain_uniform_dense']}
        if uniform['groups']['baseline_fulltrain6529']!=validation['baseline_fulltrain6529']:
            raise ValueError('Two modes do not share the identical validation baseline')
        atomic_json(output/'joint_validation_selection.json',validation_choice(groups))
    results={'baseline_fulltrain6529':[],f'fulltrain_{mode}':[]}
    for seed in SEEDS:
        head,local,state=load_heads(base,seed,labels,device)
        model,processor=make_encoder(config,state,native,device)
        split_features(config,output,cache_root,seed,'test',rows,model,processor,head,device,proof,mode)
        del model,processor;torch.cuda.empty_cache()
        _,locked,global_logits,y,records=base_scores(base,seed,'test',rows,head,local,state,device)
        replay=verify_replay(locked,records,base/f'seed_{seed}/ltsoups_rerank/test',labels,support)
        selected=load_json(output/f'seed_{seed}/selection_sealed_before_test.json')
        checkpoint=output/f'seed_{seed}/auxiliary/best.pt'
        if file_sha256(checkpoint)!=selected['checkpoint_sha256']:raise ValueError('Auxiliary head changed after validation')
        trained=torch.load(checkpoint,map_location=device,weights_only=True)
        auxiliary=CountryHead(768,len(labels)).to(device);auxiliary.load_state_dict(trained['model']);auxiliary.eval()
        x=dense_tensor(cache_root,seed,'test',device)
        with torch.no_grad():ids,scores=rerank(locked,local_scores(auxiliary,x,'classwise'),selected['weight'])
        if not torch.equal(ids.sort(1).values,global_logits.topk(5,1).indices.sort(1).values):raise ValueError('Dense head expanded global Top5')
        metric=evaluate(output/f'seed_{seed}/{mode}/test',ids,scores,y,records,labels,support,MANIFEST,seed)
        metric.update(variant=f'fulltrain_{mode}',baseline_checkpoint_sha256=proof[str(seed)]['inference.pt'],test_used_for_selection=False)
        atomic_json(output/f'seed_{seed}/{mode}/test/metrics.json',metric)
        reference=load_json(base/f'seed_{seed}/ltsoups_rerank/test/metrics.json')
        if metric['top5_accuracy']!=reference['top5_accuracy']:raise ValueError('Top5 accuracy changed')
        results['baseline_fulltrain6529'].append(reference);results[f'fulltrain_{mode}'].append(metric)
        atomic_json(output/f'seed_{seed}/baseline_replay.json',replay)
        atomic_checkpoint(output/f'seed_{seed}/inference.pt',{'version':VERSION,'mode':mode,'seed':seed,
            'base_checkpoint':str(base/f'seed_{seed}/inference.pt'),'base_sha256':proof[str(seed)]['inference.pt'],
            'auxiliary_head':{k:v.detach().cpu() for k,v in auxiliary.state_dict().items()},
            'weight':selected['weight'],'labels':labels,'size':[672,294],'candidate_pool':'base_global_top5'})
        del head,local,state,auxiliary,trained,x,locked,global_logits,y,ids,scores;torch.cuda.empty_cache()
    summaries=[summarize_results(k,v) for k,v in results.items()]
    save_csv(output/'test_mean_std.csv',summaries,list(summaries[0]))
    changes=[{'metric':field,'baseline_fulltrain_mean':summaries[0][field+'_mean'],
              'candidate_mean':summaries[1][field+'_mean'],
              'delta_percentage_points':100*(summaries[1][field+'_mean']-summaries[0][field+'_mean'])} for field in FIELDS]
    save_csv(output/'comparison_five_metrics.csv',changes,list(changes[0]))
    if verify_base(config,rows,labels)!=proof:raise ValueError('An old input changed during the job')
    done={'version':VERSION,'mode':mode,'results':summaries,'comparison':changes,'all_three_seeds_complete':True,
          'baseline_retraining':False,'old_inputs_unchanged':True,'test_used_for_selection':False,'plan_sha256':canonical_hash(plan)}
    atomic_json(output/'complete.json',done)
    print(json.dumps({'stage':'fulltrain_dense_complete',**done}),flush=True)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,required=True);parser.add_argument('--mode',choices=MODES,required=True)
    parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
    config=load_json(args.config)
    if args.verify_only:
        labels,rows,_,_=verify_split(Path(config['prepared']))
        print(json.dumps({'verified_inputs':verify_base(config,rows,labels),'baseline_mean':.6528757056427338}))
    else:
        def terminate(signum,frame):raise SystemExit(124)
        signal.signal(signal.SIGTERM,terminate)
        scratch=Path(os.environ.get('SLURM_TMPDIR') or '/tmp').resolve()
        if scratch.is_relative_to(Path(config['root']).resolve()):scratch=Path('/tmp')
        if shutil.disk_usage(scratch).free<2*1024**3:raise OSError('Need 2 GiB of node-local temporary space')
        with tempfile.TemporaryDirectory(prefix='phuc_dense_'+os.environ.get('SLURM_JOB_ID','local')+'_',dir=scratch) as temporary:
            run(config,args.mode,Path(temporary))


if __name__=='__main__':main()
