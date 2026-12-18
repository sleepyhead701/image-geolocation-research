"""E6--E10 learned crop reliability, then an explicitly scoped OSV replication."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import time

import numpy as np
import torch

from geobaseline.io import file_sha256, load_json, save_csv
from geobaseline.runtime import seed_everything
from .discriminative_local import METHODS, combine, metrics, search, top5
from .discriminative_local_study import atomic_json, compare_baseline, diagnostics
from .learned_local_evidence import (ARMS, PairwiseCropWeighter, choose_fusion, choose_selective,
                                     covered_candidate_loss, fuse_learned, selective_mask)
from .local_evidence_data import GeoFrozenData, OsvFrozenData
from .lt_soups_math import atomic_checkpoint
from .streetclip_extensions import summarize_results
from .streetclip_rerank import evaluate

VERSION='candidate-discriminative-local-evidence-learned-v1'


def tensor_data(data,device):
    names={'crops':'crops','global_features':'global_features','logits':'logits',
           'global_logits':'global','candidates':'candidates','labels':'y'}
    return {k:torch.as_tensor(data[v],device=device,dtype=torch.long if k in ('candidates','labels')
                               else torch.float32) for k,v in names.items()}


def predict_evidence(model,tensors,batch_size=256,uniform=False):
    model.eval();values=[]
    with torch.no_grad():
        for start in range(0,len(tensors['candidates']),batch_size):
            x={k:v[start:start+batch_size] for k,v in tensors.items() if k!='labels'}
            values.append(model(**x,uniform=uniform).double().cpu().numpy())
    return np.concatenate(values)


def model_from_checkpoint(path,device):
    state=torch.load(path,map_location='cpu',weights_only=True)
    model=PairwiseCropWeighter(state['arm'],state['model']['class_embeddings'],
                               **state['architecture']).to(device)
    model.load_state_dict(state['model']);model.eval()
    return model,state


def infer_selected(model,tensors,data,choice,batch_size=256,selective=None):
    """Deployable E6--E10 inference: E10 only runs the gate on selected images."""
    mask=(np.ones(len(data['baseline']),dtype=bool) if selective is None else
          selective_mask(data,selective['policy'],selective.get('threshold',0.)))
    result=data['baseline'].copy()
    if mask.any():
        subset={k:(v[torch.as_tensor(mask,device=v.device)] if k!='labels' else v)
                for k,v in tensors.items() if k!='labels'}
        p=(predict_evidence(model,subset,batch_size) if choice['gamma'] else
           np.zeros((int(mask.sum()),data['baseline'].shape[1])))
        part={k:(v[mask] if isinstance(v,np.ndarray) and len(v)==len(mask) else v)
              for k,v in data.items() if k in ('baseline','dense','old_lme','base_lambda','base_beta')}
        result[mask]=fuse_learned(part,p,choice['gamma'],choice['beta'],choice['retain_lme'])
    return result,int(mask.sum()) if choice['gamma'] else 0


def train_arm(config,out,seed,arm,embeddings,train,val,train_t,val_t,counts,cohorts,device):
    directory=out/f'seed_{seed}/{arm}';directory.mkdir(parents=True,exist_ok=True)
    marker=directory/'training_complete.json'
    if marker.exists():
        chosen=load_json(marker)
        if file_sha256(directory/'best.pt')!=chosen['checkpoint_sha256']:
            raise ValueError('Trained gate changed')
        return chosen
    seed_everything(seed+ARMS.index(arm)*1000,True)
    architecture={'dimension':train['crops'].shape[-1], 'projection':16,'hidden':48,'scale':25.}
    model=PairwiseCropWeighter(arm,embeddings,**architecture).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=1e-4)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=config['epochs'],eta_min=1e-5)
    eligible=(train['candidates']==train['y'][:,None]).any(1)
    if not eligible.any():raise ValueError('No train target is covered by global Top10')
    prior=torch.as_tensor(counts,device=device,dtype=torch.float32)
    history=[];best_positive=None;bad=0;best_epoch=None;start=time.monotonic()
    for epoch in range(1,config['epochs']+1):
        seed_everything(seed+epoch+ARMS.index(arm)*1000,True)
        order=torch.randperm(len(train['y']),device=device)
        model.train();total_loss=0.;total_covered=0
        for ids in order.split(config['batch_size']):
            x={k:v[ids] for k,v in train_t.items() if k!='labels'}
            p=model(**x)
            # Gate learning uses frozen global scores and candidate-relative evidence.
            # Dense features were ephemeral in the old experiment; no dense train
            # score is imputed. Dense is present and calibrated on Geo validation/test.
            scores=x['global_logits']+.9*config['train_gamma']*p
            loss,covered=covered_candidate_loss(scores,x['candidates'],train_t['labels'][ids],prior,config['tau'])
            if not covered:continue
            if not torch.isfinite(loss):raise ValueError('Non-finite learned evidence loss')
            optimizer.zero_grad(set_to_none=True);loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            total_loss+=float(loss.detach())*covered;total_covered+=covered
        scheduler.step()
        evidence=predict_evidence(model,val_t,config['eval_batch_size'])
        selected,grid=choose_fusion(val,evidence,cohorts,config['coefficient_grid'],metrics,top5)
        positive=max((r for r in grid if r['gamma']>0),key=lambda r:(r['val_macro_f1'],r['val_top1']))
        rank=(positive['val_macro_f1'],positive['val_top1'])
        improved=best_positive is None or rank>best_positive
        if improved:
            best_positive=rank;best_epoch=epoch;bad=0
            atomic_checkpoint(directory/'best.pt',{'version':VERSION,'arm':arm,'epoch':epoch,
                'model':{k:v.detach().cpu() for k,v in model.state_dict().items()},'architecture':architecture,
                'validation_positive_component':positive,'seed':seed,'dataset':config['dataset'],
                'base_provenance':val['provenance'],'test_used_for_selection':False})
        else:bad+=1
        row={'epoch':epoch,'train_loss':total_loss/max(total_covered,1),'covered_train':total_covered,
             'val_positive_mf1':positive['val_macro_f1'],'val_fused_mf1':selected['val_macro_f1'],
             'gamma':selected['gamma'],'beta':selected['beta'],'retain_lme':selected['retain_lme'],
             'seconds':time.monotonic()-start,'bad_epochs':bad}
        history.append(row);save_csv(directory/'history.csv',history,list(row))
        print(json.dumps({'stage':'learned_local_epoch','dataset':config['dataset'],'seed':seed,
                          'arm':arm,**row}),flush=True)
        if bad>=config['patience']:break
    del model,optimizer,scheduler;torch.cuda.empty_cache()
    model,state=model_from_checkpoint(directory/'best.pt',device)
    evidence=predict_evidence(model,val_t,config['eval_batch_size'])
    chosen,grid=choose_fusion(val,evidence,cohorts,config['coefficient_grid'],metrics,top5)
    save_csv(directory/'validation_grid.csv',grid,list(grid[0]))
    chosen.update(arm=arm,seed=seed,epoch=best_epoch,trained_epochs=len(history),
                  checkpoint_sha256=file_sha256(directory/'best.pt'),test_used_for_selection=False,
                  trained_component_separate_from_zero_weight_fallback=True,
                  train_top10_covered=int(eligible.sum()),train_total=len(eligible),
                  model_parameters=sum(p.numel() for p in model.parameters()),
                  training_objective='Covered-candidate LA-CE(G + 0.9*P); train counts, tau='+str(config['tau']))
    atomic_json(marker,chosen)
    del model;torch.cuda.empty_cache()
    return chosen


def seal_selection(out,selected):
    all_arms=set(ARMS)|{'E10_selective','E0_baseline'}
    if not all_arms.issubset(selected):raise ValueError('Missing a requested ablation')
    for arm,values in selected.items():
        if set(values)!={'406','407','408'}:raise ValueError('Seal all three seeds for every arm')
    table=[{'arm':arm,'val_macro_f1_mean':float(np.mean([v['val_macro_f1'] for v in values.values()])),
            'val_top1_mean':float(np.mean([v['val_top1'] for v in values.values()]))} for arm,values in selected.items()]
    best=max(table,key=lambda x:(x['val_macro_f1_mean'],x['val_top1_mean']))
    value={'version':VERSION,'per_arm_seed':selected,'validation_summary':table,'selected_method':best['arm'],
           'test_used_for_selection':False,'all_three_seeds_sealed':True}
    atomic_json(out/'selection_sealed_before_test.json',value)
    atomic_json(out/'all_seeds_sealed_before_test.json',{'selection_sha256':file_sha256(out/'selection_sealed_before_test.json'),
                                                       'seeds':[406,407,408],'test_used_for_selection':False})
    return value


def assert_sealed(out):
    seal=load_json(out/'all_seeds_sealed_before_test.json')
    if file_sha256(out/'selection_sealed_before_test.json')!=seal['selection_sha256']:
        raise ValueError('Validation selection changed before test')
    selected=load_json(out/'selection_sealed_before_test.json')
    for arm,values in selected['per_arm_seed'].items():
        if arm in ARMS:
            for seed,value in values.items():
                if file_sha256(out/f'seed_{seed}/{arm}/best.pt')!=value['checkpoint_sha256']:
                    raise ValueError('Trained checkpoint changed after selection')
    return selected


def report_test(out,seed,arm,scores,data,provider,chosen):
    ids,values=top5(scores,data['candidates'])
    reference,_=top5(data['baseline'],data['candidates'])
    directory=out/f'seed_{seed}/{arm}/test'
    metric=evaluate(directory,torch.from_numpy(ids.copy()),torch.from_numpy(values.copy()),
                    torch.from_numpy(data['y']),data['records'],provider.labels,provider.support,provider.manifest,seed)
    # Override the legacy helper's Top5 wording with this experiment's true pool.
    metric.update(variant=arm,candidate_count=10,returned_predictions=5,
                  prediction_score_type='Softmax over the five returned scores after reranking frozen global Top10',
                  test_used_for_selection=False,selection=chosen)
    if isinstance(provider,OsvFrozenData):
        metric['actual_osv_train_count_cohorts']=metrics(ids,data['y'],provider.counts)
        true=np.bincount(data['y'],minlength=len(provider.labels))
        pred=np.bincount(ids[:,0],minlength=len(provider.labels))
        correct=ids[:,0]==data['y']
        tp=np.bincount(data['y'][correct],minlength=len(provider.labels))
        unseen=(provider.counts==0)&(true>0)
        f1=np.divide(2*tp,true+pred,out=np.zeros(len(true),dtype=float),where=(true+pred)>0)
        metric['actual_osv_train_count_cohorts']['zero_train_supported_classes']=int(unseen.sum())
        metric['actual_osv_train_count_cohorts']['zero_train_test_images']=int(true[unseen].sum())
        metric['actual_osv_train_count_cohorts']['zero_train_macro_f1']=float(f1[unseen].mean()) if unseen.any() else None
        metric['legacy_cohorts_are_geoguessr_metadata']=True
    atomic_json(directory/'metrics.json',metric)
    atomic_json(directory/'paired_changes.json',diagnostics(data,ids,reference,provider.cohorts))
    return metric


def train_and_select(config,out,provider,device):
    selected={arm:{} for arm in ('E0_baseline',*ARMS,'E10_selective')}
    if isinstance(provider,OsvFrozenData):
        for arm in (*METHODS[1:],'E0_retuned'):selected[arm]={}
    for seed in (406,407,408):
        train=provider.load(seed,'train');val=provider.load(seed,'val')
        train_t=tensor_data(train,device);val_t=tensor_data(val,device)
        _,local=provider.heads(seed);embeddings=local.linear.weight.detach().clone()
        base=metrics(top5(val['baseline'],val['candidates'])[0],val['y'],provider.cohorts)
        selected['E0_baseline'][str(seed)]={'val_macro_f1':base['macro_f1_supported'],
                                          'val_top1':base['top1_accuracy'],'test_used_for_selection':False}
        for arm in ARMS:
            selected[arm][str(seed)]=train_arm(config,out,seed,arm,embeddings,train,val,train_t,val_t,
                                               provider.counts,provider.cohorts,device)
        model,_=model_from_checkpoint(out/f'seed_{seed}/E9_full/best.pt',device)
        evidence=predict_evidence(model,val_t,config['eval_batch_size'])
        e9=selected['E9_full'][str(seed)]
        proposed=fuse_learned(val,evidence,e9['gamma'],e9['beta'],e9['retain_lme'])
        choice,history=choose_selective(val,proposed,provider.cohorts,config['selective_thresholds'],metrics,top5)
        choice.update(checkpoint_sha256=e9['checkpoint_sha256'],source_arm='E9_full',test_used_for_selection=False)
        selected['E10_selective'][str(seed)]=choice
        directory=out/f'seed_{seed}/E10_selective';directory.mkdir(parents=True,exist_ok=True)
        save_csv(directory/'validation_grid.csv',history,list(history[0]));atomic_json(directory/'selection.json',choice)
        if isinstance(provider,OsvFrozenData):
            for arm in (*METHODS[1:],'E0_retuned'):
                # There is no dense head in this OSV reference. Never select beta>0.
                best,grid=search(val,arm,config['coefficient_grid'],config['temperature_grid'],provider.cohorts,dense_grid=[0.])
                selected[arm][str(seed)]=best
                directory=out/f'seed_{seed}/{arm}';directory.mkdir(parents=True,exist_ok=True)
                save_csv(directory/'validation_grid.csv',grid,list(grid[0]))
        del train,val,train_t,val_t,model,local;torch.cuda.empty_cache()
    return seal_selection(out,selected)


def test_selected(config,out,provider,device):
    selected=assert_sealed(out);per_arm={arm:[] for arm in selected['per_arm_seed']}
    per_arm['E9_uniform_gate_control']=[]
    for seed in (406,407,408):
        assert_sealed(out)
        data=provider.load(seed,'test');tensors=tensor_data(data,device)
        if isinstance(provider,GeoFrozenData):
            atomic_json(out/f'seed_{seed}/baseline_replay.json',compare_baseline(data,seed,provider.config,provider.labels))
        predictions={}
        for arm in selected['per_arm_seed']:
            value=selected['per_arm_seed'][arm][str(seed)]
            if arm=='E0_baseline':scores=data['baseline']
            elif arm in ARMS:
                model,state=model_from_checkpoint(out/f'seed_{seed}/{arm}/best.pt',device)
                evidence=predict_evidence(model,tensors,config['eval_batch_size'])
                scores=fuse_learned(data,evidence,value['gamma'],value['beta'],value['retain_lme'])
                if arm=='E9_full':
                    p_uniform=predict_evidence(model,tensors,config['eval_batch_size'],uniform=True)
                    control=fuse_learned(data,p_uniform,value['gamma'],value['beta'],value['retain_lme'])
                    per_arm['E9_uniform_gate_control'].append(report_test(out,seed,'E9_uniform_gate_control',control,data,provider,value))
                    # Inspect a predetermined sample; no selection by test correctness.
                    tiny={k:v[:64] for k,v in tensors.items() if k!='labels'}
                    with torch.no_grad():_,detail=model(**tiny,details=True)
                    atomic_json(out/f'seed_{seed}/learned_pair_evidence_cases.json',{
                        'selection':'First 64 manifest-ordered test images; independent of correctness',
                        'relative_paths':[r['relative_path'] for r in data['records'][:64]],
                        'candidates':data['candidates'][:64].tolist(),
                        'logits':data['logits'][:64].tolist(),
                        **{k:v.cpu().tolist() for k,v in detail.items()}})
                del model;torch.cuda.empty_cache()
            elif arm=='E10_selective':
                e9=predictions['E9_full']
                mask=selective_mask(data,value['policy'],value['threshold'])
                model,_=model_from_checkpoint(out/f'seed_{seed}/E9_full/best.pt',device)
                e9_choice=selected['per_arm_seed']['E9_full'][str(seed)]
                scores,gate_images=infer_selected(model,tensors,data,e9_choice,config['eval_batch_size'],value)
                if not np.allclose(scores,np.where(mask[:,None],e9,data['baseline']),atol=1e-6,rtol=1e-6):
                    raise ValueError('Selective execution differs from the full paired reference')
                del model;torch.cuda.empty_cache()
                atomic_json(out/f'seed_{seed}/E10_selective/test_mask_summary.json',{
                    'fraction_reranked':float(mask.mean()),'images_reranked':int(mask.sum()),
                    'labels_used_for_mask':False,'gate_images_evaluated':gate_images,
                    'gate_execution_is_selective':True,
                    'note':'This experiment also evaluates full E9 as a separate ablation; that extra audit cost is not an E10 inference requirement'})
            else:
                scores=combine(data,arm,value['local_weight'],0.,value.get('temperature'))
            predictions[arm]=scores
            per_arm[arm].append(report_test(out,seed,arm,scores,data,provider,value))
        atomic_json(out/f'seed_{seed}/inference_recipe.json',{
            'version':VERSION,'dataset':config['dataset'],'protocol':provider.protocol,
            'source_snapshot_sha256':config['source_snapshot_sha256'],
            'hyperparameters':{arm:values[str(seed)] for arm,values in selected['per_arm_seed'].items()},
            'swap_symmetric_weights':True,'candidate_count':10,'encoder_and_classifier_frozen':True})
        del data,tensors;torch.cuda.empty_cache()
    summary=[summarize_results(arm,values) for arm,values in per_arm.items()]
    if not provider.unchanged():raise ValueError('Protected input changed during study')
    if isinstance(provider,GeoFrozenData):
        baseline=next(r for r in summary if r['variant']=='E0_baseline')
        frozen=load_json(provider.config['frozen_baseline'])['test_summary_fraction_units']
        for key in ('macro_f1_supported_mean','top1_accuracy_mean','top5_accuracy_mean'):
            if abs(baseline[key]-frozen[key])>1e-12:raise ValueError('Frozen baseline failed exact replay')
    save_csv(out/'test_mean_std.csv',summary,list(summary[0]))
    done={'version':VERSION,'dataset':config['dataset'],'protocol':provider.protocol,'results':summary,
          'selection':selected,'all_three_seeds_complete':True,'old_inputs_unchanged':True,
          'test_used_for_selection':False,'completed_at':datetime.now().astimezone().isoformat()}
    atomic_json(out/'complete.json',done)
    print(json.dumps({'stage':'learned_local_complete','dataset':config['dataset'],'results':summary}),flush=True)
    return done


def run(config):
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
        raise RuntimeError('Run under one allocated MIG 35GB')
    properties=torch.cuda.get_device_properties(0)
    if properties.total_memory>36*1024**3:
        raise RuntimeError('A full GPU allocation exceeds the requested MIG 35GB scope')
    root=Path(config['root']).resolve();out=Path(config['output_root']).resolve()
    if not out.is_relative_to(root/'runs'):raise ValueError('Study output leaves project runs')
    out.mkdir(parents=True,exist_ok=True);device=torch.device('cuda')
    atomic_json(out/'allocation.json',{'visible_gpus':1,'device_name':properties.name,
                'total_memory_bytes':properties.total_memory,
                'job_id':__import__('os').environ.get('SLURM_JOB_ID')})
    for name,kind in (('geoguessr',GeoFrozenData),('osv',OsvFrozenData)):
        target=out/name;target.mkdir(parents=True,exist_ok=True)
        if (target/'complete.json').exists():continue
        provider=kind(config[name],target)
        current=dict(config,dataset=name)
        atomic_json(target/'experiment.json',{'version':VERSION,'config':current,'protocol':provider.protocol,
                    'arms':list(ARMS)+['E10_selective'],'learned_gates_only':True,
                    'all_seed_validation_before_test':True,'source_snapshot_sha256':config['source_snapshot_sha256']})
        if not (target/'all_seeds_sealed_before_test.json').exists():train_and_select(current,target,provider,device)
        test_selected(current,target,provider,device)
        del provider;torch.cuda.empty_cache()
    done={'version':VERSION,'geoguessr_complete':True,'osv_spatial_subset_complete':True,
          'osv_full_5m_run':False,'job_id':__import__('os').environ.get('SLURM_JOB_ID'),
          'completed_at':datetime.now().astimezone().isoformat()}
    atomic_json(out/'complete.json',done)
    return done


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--config',type=Path,required=True)
    args=parser.parse_args();torch.set_num_threads(4);run(load_json(args.config))


if __name__=='__main__':main()
