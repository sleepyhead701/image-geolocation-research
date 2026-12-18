"""E0--E5 CPU-only pilot on frozen four-crop logits and the frozen Top-10 baseline."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch

from geobaseline.io import file_sha256,load_json,save_csv
from .cache import canonical_hash
from .candidate_study import load_table,table_spec
from .discriminative_local import (METHODS,combine,lme,metrics,pair_evidence,search,top5)
from .durable_json import atomic_json as durable_json
from .fulltrain_clahe_study import verify_uniform
from .fulltrain_dense_study import load_heads,verify_base
from .geobench_train import MANIFEST,verify_split
from .streetclip_extensions import summarize_results
from .streetclip_rerank import evaluate

VERSION='candidate-discriminative-local-evidence-phase1-v1'
VARIANTS=(*METHODS,'E0_retuned')


def atomic_json(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);durable_json(p,value)


def records_for(rows,split):
    indices=[i for i,r in enumerate(rows) if r['split']==split]
    return indices,[rows[i] for i in indices]


def verify_inputs(config,labels,rows):
    base=verify_base(config,rows,labels);uniform=verify_uniform(config,labels)
    frozen=load_json(config['frozen_baseline'])
    if frozen['baseline_id']!='streetclip_fulltrain_ema_uniform_top10_20261213' or frozen['candidate_count']!=10:
        raise ValueError('Use the frozen 65.7275% Top-10 baseline')
    if file_sha256(config['frozen_baseline'])!=config['frozen_baseline_sha256']:
        raise ValueError('Frozen baseline declaration changed')
    old=Path(config['candidate_run'])/'adaptive';protected={}
    for seed in config['seeds']:
        for split in ('val','test'):
            for name in ('scores.npz','complete.json'):
                path=old/f'seed_{seed}/handoff/{split}'/name
                key=f'seed_{seed}/handoff/{split}/{name}'
                actual=file_sha256(path)
                if actual!=config['expected_handoff'][key]:raise ValueError('Saved baseline scores changed')
                protected[key]=actual
    return {'base':base,'uniform':uniform,'handoff':protected,'frozen_baseline':config['frozen_baseline_sha256']}


@torch.no_grad()
def load_split(config,seed,split,labels,rows):
    """No image/encoder work and no fitted statistics; all 124 classifier rows stay frozen."""
    indices,records=records_for(rows,split)
    source=Path(config['candidate_run'])/f'adaptive/seed_{seed}/handoff/{split}'
    table=load_table(source,table_spec(config,seed,split,records,'frozen_uniform'),'cpu')
    candidates=table['order'][:,:10].numpy().astype(np.int64)
    baseline=np.take_along_axis(table['scores'].numpy(),candidates,axis=1).astype(np.float64)
    head,local,state=load_heads(Path(config['base_run']),seed,labels,torch.device('cpu'))
    directory=Path(config['base_run'])/f'seed_{seed}/features'
    x=torch.from_numpy(np.load(directory/'crops.npy',mmap_mode='r')[indices].copy())
    gx=torch.from_numpy(np.load(directory/'global.npy',mmap_mode='r')[indices].copy())
    n=len(x);raw=local(x.reshape(n*4,768)).reshape(n,4,124)
    old_lme=torch.logsumexp(raw,dim=1)-np.log(4.)
    global_logits=head(gx)
    logits=np.take_along_axis(raw.numpy(),candidates[:,None,:],axis=2).astype(np.float64)
    old_lme=np.take_along_axis(old_lme.numpy(),candidates,axis=1).astype(np.float64)
    g=np.take_along_axis(global_logits.numpy(),candidates,axis=1).astype(np.float64)
    frozen=load_json(config['frozen_baseline'])['seeds'][str(seed)]
    if state['lambda']!=frozen['local_weight']:raise ValueError('Frozen local coefficient changed')
    lam=frozen['local_weight'];beta=frozen['dense_weight']
    if beta<=0:raise ValueError('Recover the dense score only when its pinned baseline coefficient is positive')
    # The persisted S0 was calculated by the exact original GPU pipeline. This
    # algebraic residual retains that S0 exactly, including FP32 rounding. It is
    # an effective dense term, not freshly extracted or newly trained features.
    dense=(baseline-g-lam*old_lme)/beta
    result={'baseline':baseline,'logits':logits,'old_lme':old_lme,'global':g,'dense':dense,
        'candidates':candidates,'base_lambda':lam,'base_beta':beta,'records':records,
        'y':np.array([int(r['label_id']) for r in records],dtype=np.int64),
        'provenance':{'split':split,'seed':seed,'paths_sha256':canonical_hash([r['relative_path'] for r in records]),
            'base_checkpoint_sha256':frozen['base_checkpoint']['sha256'],
            'crop_feature_sha256':config['expected_inputs'][str(seed)]['features/crops.npy'],
            'handoff_scores_sha256':config['expected_handoff'][f'seed_{seed}/handoff/{split}/scores.npz'],
            'dense_term':'(Saved baseline S0 - frozen G_CPU - lambda*LME_CPU)/pinned_beta; effective dense residual preserves original saved baseline arithmetic',
            'dtype_for_grid':'float64; original input features and S0 stay unchanged',
            'cpu_lme_vs_float64_lme_max_abs_error':float(np.max(np.abs(old_lme-lme(logits))))}}
    if not all(np.isfinite(result[k]).all() for k in ('baseline','logits','old_lme','global','dense')):
        raise ValueError('Non-finite frozen evidence')
    p=pair_evidence(logits);expected=10/9*(logits.mean(1)-logits.mean((1,2))[:,None])
    if not np.allclose(p,expected,atol=1e-12,rtol=1e-12):raise ValueError('Pairwise-uniform identity failed')
    return result


def compare_baseline(data,seed,config,labels):
    import csv
    ids,_=top5(data['baseline'],data['candidates'])
    directory=Path(config['candidate_run'])/f'adaptive/seed_{seed}/validation_selected/test'
    rows=list(csv.DictReader((directory/'predictions.csv').open()))
    bypath={r['relative_path']:r for r in rows}
    for record,top in zip(data['records'],ids):
        old=json.loads(bypath[record['relative_path']]['top5_labels'])
        if [labels[i] for i in top]!=old:raise ValueError('Exact ordered baseline Top-5 replay failed')
    return {'ordered_top5_mismatches':0,'images':len(rows),'reference':str(directory)}


def validation(config,out,labels,rows,support,counts):
    chosen={m:{} for m in VARIANTS};baseline_rows=[]
    for seed in config['seeds']:
        data=load_split(config,seed,'val',labels,rows)
        atomic_json(out/f'seed_{seed}/validation_provenance.json',data['provenance'])
        base_ids,_=top5(data['baseline'],data['candidates']);base=metrics(base_ids,data['y'],counts)
        baseline_rows.append(base)
        chosen['E0_baseline'][str(seed)]={'method':'E0_baseline','local_weight':data['base_lambda'],
            'dense_weight':data['base_beta'],'temperature':None,'test_used_for_selection':False,
            'val_macro_f1':base['macro_f1_supported'],'val_top1':base['top1_accuracy']}
        for method in ('E0_retuned','E1_mean','E2_max','E3_pair_uniform','E4_pair_softmax','E5_pair_softmax_plus_lme'):
            start=time.monotonic()
            selected,history=search(data,method,config['coefficient_grid'],config['temperature_grid'],counts,
                progress=lambda m,t,b:print(json.dumps({'stage':'validation_search','seed':seed,'method':m,
                    'temperature':t,'best_val_mf1':b['val_macro_f1']}),flush=True))
            selected['seed']=seed;selected['seconds']=time.monotonic()-start
            chosen[method][str(seed)]=selected
            directory=out/f'seed_{seed}/{method}';directory.mkdir(parents=True,exist_ok=True)
            save_csv(directory/'validation_grid.csv',history,list(history[0]))
            atomic_json(directory/'selection.json',selected)
        # E3 is a true matched control, not an independently different hypothesis.
        e1=chosen['E1_mean'][str(seed)];e3=chosen['E3_pair_uniform'][str(seed)]
        a,b=e1['local_weight'],e1['dense_weight']
        s1=combine(data,'E1_mean',a,b);s3=combine(data,'E3_pair_uniform',a,b)
        ids1,_=top5(s1,data['candidates']);ids3,_=top5(s3,data['candidates'])
        if not np.array_equal(ids1,ids3) or abs(e1['val_macro_f1']-e3['val_macro_f1'])>1e-12:
            raise ValueError('Uniform-pair and mean-logit matched controls differ')
        atomic_json(out/f'seed_{seed}/uniform_pair_equivalence.json',{'passed':True,'images':len(ids1),
            'identity':'P_uniform(c)=K/(K-1)*(mean_r(z_rc)-mean_candidates(mean_r(z_rj)))',
            'raw_pair_coefficient':'alpha_raw=(K-1)/K*gamma; K=10 => 0.9*gamma',
            'max_centered_score_difference':float(np.max(np.abs((s1-s3)-(s1-s3).mean(1)[:,None])))})
    rows_summary=[]
    for method,perseed in chosen.items():
        rows_summary.append({'method':method,'val_macro_f1_mean':sum(r['val_macro_f1'] for r in perseed.values())/3,
                             'val_top1_mean':sum(r['val_top1'] for r in perseed.values())/3})
    order=['E0_baseline','E0_retuned','E1_mean','E3_pair_uniform','E2_max','E4_pair_softmax','E5_pair_softmax_plus_lme']
    best=max(rows_summary,key=lambda r:(r['val_macro_f1_mean'],r['val_top1_mean'],-order.index(r['method'])))
    value={'version':VERSION,'per_method_seed':chosen,'validation_summary':rows_summary,'selected_method':best['method'],
        'test_used_for_selection':False,'all_three_seeds_sealed':True,
        'matched_grid_control':'E0_retuned separates coefficient retuning from a new pooling rule',
        'frozen_baseline_id':load_json(config['frozen_baseline'])['baseline_id']}
    atomic_json(out/'selection_sealed_before_test.json',value)
    atomic_json(out/'all_seeds_sealed_before_test.json',{'seeds':config['seeds'],
        'selection_sha256':file_sha256(out/'selection_sealed_before_test.json'),'test_used_for_selection':False})
    return value


def diagnostics(data,ids,baseline_ids,counts):
    y=data['y'];before=baseline_ids[:,0]==y;after=ids[:,0]==y
    initial5=(baseline_ids==y[:,None]).any(1);final5=(ids==y[:,None]).any(1)
    result={}
    for name,mask in [('all',np.ones(len(y),dtype=bool)),('1-19',counts[y]<=19),
                     ('20-99',(counts[y]>=20)&(counts[y]<=99))]:
        result[name]={'images':int(mask.sum()),'top1_wrong_to_correct':int((mask&~before&after).sum()),
            'top1_correct_to_wrong':int((mask&before&~after).sum()),
            'top5_added_correct':int((mask&~initial5&final5).sum()),'top5_lost_correct':int((mask&initial5&~final5).sum()),
            'candidate_coverage':float((data['candidates'][mask]==y[mask,None]).any(1).mean()) if mask.any() else 0.,
            'final_recall5':float(final5[mask].mean()) if mask.any() else 0.}
    return result


def pair_cases(data,temperature,labels,limit=64):
    n=min(limit,len(data['logits']));z=data['logits'][:n]
    p,detail=pair_evidence(z,temperature,True)
    # Record image/order chosen independently of correctness; no cherry-picked success cases.
    return {'selection':'First 64 manifest-ordered test images, independent of labels/correctness',
        'temperature':temperature,'candidate_labels':[[labels[i] for i in row] for row in data['candidates'][:n]],
        'paths':[r['relative_path'] for r in data['records'][:n]],'crop_logits':z.tolist(),
        'pairs':detail['pairs'].tolist(),'weights_N_R_pairs':detail['weights'].tolist(),
        'pair_margins':detail['margins'].tolist(),'candidate_pair_scores':p.tolist(),
        'interpretation':'Weights are model-score evidence, not proof of OCR/objects or causal visual validity'}


def test(config,out,selection,labels,rows,support,counts):
    marker=load_json(out/'all_seeds_sealed_before_test.json')
    if marker['selection_sha256']!=file_sha256(out/'selection_sealed_before_test.json'):
        raise ValueError('Validation choices changed before test')
    results={m:[] for m in VARIANTS}
    for seed in config['seeds']:
        data=load_split(config,seed,'test',labels,rows)
        atomic_json(out/f'seed_{seed}/test_provenance.json',data['provenance'])
        atomic_json(out/f'seed_{seed}/baseline_replay.json',compare_baseline(data,seed,config,labels))
        base_ids,_=top5(data['baseline'],data['candidates']);saved={}
        for method in VARIANTS:
            chosen=selection['per_method_seed'][method][str(seed)]
            score=combine(data,method,chosen['local_weight'],chosen['dense_weight'],chosen['temperature'])
            ids,scores=top5(score,data['candidates']);saved[method]=ids.astype(np.uint8)
            if not np.all((ids[:,:,None]==data['candidates'][:,None,:]).any(2)):
                raise ValueError('Local evidence changed the frozen global Top-10 pool')
            metric=evaluate(out/f'seed_{seed}/{method}/test',torch.from_numpy(ids.copy()),torch.from_numpy(scores.copy()),
                torch.from_numpy(data['y']),data['records'],labels,support,MANIFEST,seed)
            metric.update(variant=method,test_used_for_selection=False)
            atomic_json(out/f'seed_{seed}/{method}/test/metrics.json',metric)
            atomic_json(out/f'seed_{seed}/{method}/test/paired_changes.json',diagnostics(data,ids,base_ids,counts))
            results[method].append(metric)
        if not np.array_equal(saved['E1_mean'],saved['E3_pair_uniform']):
            raise ValueError('Test mean-logit and pair-uniform controls differ')
        chosen=selection['per_method_seed']['E4_pair_softmax'][str(seed)]
        atomic_json(out/f'seed_{seed}/pair_evidence_cases.json',pair_cases(data,chosen['temperature'],labels))
        atomic_json(out/f'seed_{seed}/inference_recipe.json',{'version':VERSION,'seed':seed,
            'selected_method':selection['selected_method'],
            'hyperparameters':selection['per_method_seed'][selection['selected_method']][str(seed)],
            'base_checkpoint':config['base_run']+f'/seed_{seed}/inference.pt',
            'base_checkpoint_sha256':config['expected_inputs'][str(seed)]['inference.pt'],
            'uniform_checkpoint':config['uniform_run']+f'/seed_{seed}/inference.pt',
            'uniform_checkpoint_sha256':config['expected_uniform'][str(seed)]['inference.pt']['sha256'],
            'source_snapshot_sha256':config['source_snapshot_sha256'],'candidate_count':10,'returned_predictions':5,
            'pair_coefficient':'raw alpha=0.9*local_weight','new_training':False})
    return [summarize_results(m,v) for m,v in results.items()]


def run(config):
    if torch.cuda.is_available():raise RuntimeError('This phase-1 job must run on CPU with no GPU allocation')
    if config['seeds']!=[406,407,408]:raise ValueError('Keep all three frozen seeds')
    root=Path(config['root']).resolve();out=Path(config['output_root']).resolve()
    for p in (out,Path(config['base_run']),Path(config['uniform_run']),Path(config['candidate_run'])):
        if not p.resolve().is_relative_to(root):raise ValueError('Path outside project')
    if any(out.is_relative_to(Path(config[n]).resolve()) for n in ['base_run','uniform_run','candidate_run']):
        raise ValueError('Use a new isolated output')
    labels,rows,support,_=verify_split(Path(config['prepared']));counts=np.array([int(r['unique_images']) for r in support])
    proof=verify_inputs(config,labels,rows);out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():return load_json(out/'complete.json')
    atomic_json(out/'experiment.json',{'version':VERSION,'config':config,'started_at':datetime.now().astimezone().isoformat(),
        'encoder_training':False,'head_training':False,'new_image_extraction':False,'candidate_count':10,
        'cpu_only':True,'all_seed_validation_before_test':True,'variants':list(VARIANTS)})
    selected=validation(config,out,labels,rows,support,counts)
    summary=test(config,out,selected,labels,rows,support,counts)
    if verify_inputs(config,labels,rows)!=proof:raise ValueError('A protected old input changed')
    frozen=load_json(config['frozen_baseline'])['test_summary_fraction_units']
    actual=next(v for v in summary if v['variant']=='E0_baseline')
    for key in ('macro_f1_supported_mean','top1_accuracy_mean','top5_accuracy_mean'):
        if abs(actual[key]-frozen[key])>1e-12:raise ValueError('Frozen 65.7275% baseline summary did not replay')
    save_csv(out/'test_mean_std.csv',summary,list(summary[0]))
    done={'version':VERSION,'results':summary,'selection':selected,'all_three_seeds_complete':True,
        'old_inputs_unchanged':True,'frozen_baseline_replayed':True,'cpu_only':True,
        'no_encoder_or_head_training':True,'test_used_for_selection':False,
        'completed_at':datetime.now().astimezone().isoformat()}
    atomic_json(out/'complete.json',done);print(json.dumps({'stage':'discriminative_local_complete',**done}),flush=True)
    return done


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--verify-only',action='store_true');args=p.parse_args();config=load_json(args.config)
    torch.set_num_threads(4)
    if args.verify_only:
        labels,rows,_,_=verify_split(Path(config['prepared']));proof=verify_inputs(config,labels,rows)
        print(json.dumps({'verified_inputs':True,'protected_input_groups':list(proof),'cpu_only':True}));return
    run(config)


if __name__=='__main__':main()
