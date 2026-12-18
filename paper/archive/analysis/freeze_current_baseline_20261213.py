"""Read-only server audit, then freeze the user's current Top-10 baseline locally."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from hpc.deploy_gated_v2 import remote_python

WORKER=r'''
from pathlib import Path
from collections import Counter
from datetime import datetime
from statistics import mean,stdev
import csv,hashlib,json,torch
root=Path('/datastore/binhvp/DinhThienPhuc')
source=root/'projects/candidate_study_20261212_154729'
run=root/'runs/candidate_study_20261212_154729/adaptive'
config=json.loads((source/'study.json').read_text())
prepared=Path(config['prepared']);base=Path(config['base_run']);uniform=Path(config['uniform_run'])
def read(p):return json.loads(p.read_text())
def sha(p):
 with p.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
labels=read(prepared/'labels.json');support=list(csv.DictReader((prepared/'class_support.csv').open()))
data=read(prepared/'summary.json');manifest=list(csv.DictReader((prepared/'manifest.csv').open()))
assert sha(prepared/'manifest.csv')==data['manifest_sha256']=='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
test={r['relative_path']:r['label'] for r in manifest if r['split']=='test'}
assert len(test)==7504 and len(labels)==124
selection=read(run/'selection_sealed_before_test.json');seal=read(run/'all_seeds_sealed_before_test.json')
assert selection['chosen_policy']=='B1_top10' and selection['test_used_for_selection'] is False
assert sha(run/'selection_sealed_before_test.json')==seal['selection_sha256']
done=read(run/'complete.json');assert done['all_three_seeds_complete'] and done['old_inputs_unchanged']
target=next(v for v in done['results'] if v['variant']=='B1_top10')
seeds={};recomputed=[]
for seed in [406,407,408]:
 d=run/f'seed_{seed}/validation_selected/test';metric=read(d/'metrics.json')
 rows=list(csv.DictReader((d/'predictions.csv').open()));paths=[r['relative_path'] for r in rows]
 assert len(rows)==len(set(paths))==7504 and set(paths)==set(test)
 truth=Counter();pred=Counter();tp=Counter();correct1=0;correct5=0
 for r in rows:
  y=test[r['relative_path']];assert y==r['true_label']
  ids=json.loads(r['top5_labels']);assert len(ids)==len(set(ids))==5 and set(ids)<=set(labels)
  assert r['predicted_label']==ids[0]
  truth[y]+=1;pred[ids[0]]+=1
  if y==ids[0]:tp[y]+=1;correct1+=1
  if y in ids:correct5+=1
 f1={label:2*tp[label]/(truth[label]+pred[label]) if truth[label]+pred[label] else 0. for label in labels}
 supported=[label for label in labels if truth[label]];assert len(supported)==111
 audit={'top1_accuracy':correct1/7504,'top5_accuracy':correct5/7504,
        'macro_f1_supported':mean(f1[label] for label in supported)}
 for key,value in audit.items():assert abs(metric[key]-value)<1e-12,(seed,key)
 for name,lo,hi in [('1-19',1,19),('20-99',20,99)]:
  chosen=[r['label'] for r in support if lo<=int(r['unique_images'])<=hi and truth[r['label']]]
  value=mean(f1[label] for label in chosen)
  assert abs(metric['cohorts_by_unique_image_count'][name]['macro_f1_supported']-value)<1e-12
  audit['macro_f1_'+name]=value
 bp=base/f'seed_{seed}/inference.pt';up=uniform/f'seed_{seed}/inference.pt'
 bsha=sha(bp);usha=sha(up)
 assert bsha==config['expected_inputs'][str(seed)]['inference.pt']
 assert usha==config['expected_uniform'][str(seed)]['inference.pt']['sha256']
 b=torch.load(bp,map_location='cpu',weights_only=True);u=torch.load(up,map_location='cpu',weights_only=True)
 assert b['labels']==u['labels']==labels and b['seed']==u['seed']==seed and u['base_sha256']==bsha
 seeds[str(seed)]={'base_checkpoint':{'path':str(bp),'sha256':bsha},
  'uniform_checkpoint':{'path':str(up),'sha256':usha},'local_weight':b['lambda'],'dense_weight':u['weight'],
  'global_head_scale':b['scale'],'uniform_head_scale':25.,'metrics':metric,'recomputed_metrics':audit,
  'prediction_csv':{'path':str(d/'predictions.csv'),'sha256':sha(d/'predictions.csv')},
  'metric_json':{'path':str(d/'metrics.json'),'sha256':sha(d/'metrics.json')}}
 recomputed.append(audit)
for key in ['top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99']:
 assert abs(mean(r[key] for r in recomputed)-target[key+'_mean'])<1e-12
 assert abs(stdev(r[key] for r in recomputed)-target[key+'_std'])<1e-12
snapshot=read(source/'snapshot_sha256.json')
science={n:v for n,v in snapshot.items() if n.startswith(('geofusion/','geobaseline/')) and n.endswith('.py')}
assert all(sha(source/n)==wanted for n,wanted in science.items())
print(json.dumps({'checked_at':datetime.now().astimezone().isoformat(),'source':str(source),
 'result_run':str(run),'job_id':'381644','validation_selection':selection,
 'selection_sha256':sha(run/'selection_sealed_before_test.json'),'seeds':seeds,'summary':target,
 'manifest_sha256':data['manifest_sha256'],'labels':labels,'prepared':str(prepared),
 'native_weights':b['native_weights'],'source_files_sha256':science,
 'independent_audit':{'passed':True,'prediction_rows':22512,'unique_images_per_seed':7504,
 'test_supported_classes':111,'metrics_recomputed':['Top1','Top5','MacroF1','F1_1-19','F1_20-99'],
 'three_seed_means_and_sample_sd_match':True,'base_checkpoints_match':True,'uniform_checkpoints_match':True}}))
'''


def main():
    command='import os,subprocess\np=subprocess.run(["/datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python","-c",'+repr(WORKER)+'],env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1"),capture_output=True,text=True,timeout=90)\nif p.returncode:raise RuntimeError(p.stdout+p.stderr)\nprint(p.stdout.strip())'
    audit=remote_python(command,timeout=110)
    folder=ROOT/'artifacts/current_baseline_top10_20261213';folder.mkdir(parents=True,exist_ok=True)
    audit_path=folder/'independent_audit.json';audit_path.write_text(json.dumps(audit,indent=2)+'\n',encoding='utf-8')
    frozen={'baseline_id':'streetclip_fulltrain_ema_uniform_top10_20261213','status':'frozen_current_baseline',
       'authorization':'User explicitly requested to finalize the highest current baseline on 2026-12-13',
       'frozen_at_server_local':audit['checked_at'],'method':'Full-train LoRA + EMA + classifier/reranker retraining + uniform dense + global Top10 candidate reranking',
       'reference_job':'381644','policy':'B1_top10','candidate_count':10,'returned_predictions':5,
       'score_formula':'S = G + local_weight * L + dense_weight * D; global_order(G)[:10], ranked by S',
       'local_pooling':'Classwise log-mean-exp across the four E2 crops, temperature 1',
       'dense_pooling':'Uniform dense value-path readout on valid patches of the masked 672x294 global image',
       'selection':'B1_top10 selected on validation across seeds 406/407/408 before test evaluation',
       'seed_protocol':'Three separate models and metrics; mean +/- sample SD, not an ensemble',
       'seeds':audit['seeds'],'dataset':{'images':49996,'train':34997,'val':7495,'test':7504,
         'output_classes':124,'test_supported_classes':111,'manifest_sha256':audit['manifest_sha256'],
         'prepared_remote':audit['prepared']},'test_summary_fraction_units':audit['summary'],
       'components':{'clahe':False,'xai_dense':False,'ranking_loss':False,'adaptive_k':False},
       'global_canvas':[672,294],'crop_canvas':[336,336],'crop_count':4,'mask_ui':True,
       'pretrained':audit['native_weights'],'source_remote':audit['source'],'results_remote':audit['result_run'],
       'source_files_sha256':audit['source_files_sha256'],'validation_selection_sha256':audit['selection_sha256'],
       'inference_entrypoints':['geofusion.candidate_methods.global_order','geofusion.candidate_methods.rank_candidates',
          'geofusion.fulltrain_dense_features.dense_readout','geofusion.streetclip_rerank.local_scores'],
       'independent_audit_local':str(audit_path.relative_to(ROOT)).replace('\\','/'),
       'comparison_to_uniform_top5':{'macro_f1_delta_percentage_points':100*(audit['summary']['macro_f1_supported_mean']-.6571529705982385),
          'interpretation':'Numerically highest in this completed study; the gain is small and statistical significance has not been established'},
       'new_training_or_slurm_jobs_submitted':False}
    target=ROOT/'configs/current_best_baseline.json'
    if target.exists() and json.loads(target.read_text())['baseline_id']!=frozen['baseline_id']:
        raise ValueError('Refusing to replace a different frozen baseline')
    target.write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')
    (folder/'baseline_manifest.json').write_text(json.dumps(frozen,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'frozen_config':str(target),'baseline_id':frozen['baseline_id'],
       'independent_audit':audit['independent_audit'],'metrics':audit['summary'],
       'weights':{s:{'local':v['local_weight'],'dense':v['dense_weight']} for s,v in audit['seeds'].items()}}))


if __name__=='__main__':main()
