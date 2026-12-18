"""CPU-only read-only audit of saved weights and validation embeddings."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'analysis'))
from check_clahe_ltsoups_results import query

DIAGNOSTIC=r'''
import csv,hashlib,json,sys
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(2)
root=Path('/datastore/binhvp/DinhThienPhuc')
source=root/'projects/geoguessr_lt_soups_geolocation_20261201_171212'
sys.path.insert(0,str(source))
from geobaseline.runtime import seed_everything
from geofusion.foundation_train import CountryHead
from geofusion.lt_soups_math import lora_deltas,average_states,recursive_average
from geofusion.streetclip_rerank import rank_report
run=root/'runs/lt_soups_geolocation_20261201_171212'
baseline=root/'runs/geobench_20261121_143145/ours'
prepared=root/'projects/geobench_20261121_143145/artifacts/streetclip_visual_split_20261110'
frozen=root/'runs/streetclip_extensions_20261112_141508/resolution672/features'
def load(p):return torch.load(p,map_location='cpu',weights_only=True)
def sha(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def state_diff(a,b):
 assert a.keys()==b.keys()
 return max(float((a[k]-b[k]).abs().max()) for k in a)
with (prepared/'manifest.csv').open() as f:rows=list(csv.DictReader(f))
with (prepared/'class_support.csv').open() as f:support=list(csv.DictReader(f))
labels=json.loads((prepared/'labels.json').read_text())
ids=[i for i,r in enumerate(rows) if r['split']=='val']
y=torch.tensor([int(rows[i]['label_id']) for i in ids])
xf=torch.from_numpy(np.load(frozen/'features.npy',mmap_mode='r')[ids].copy())
counts=torch.bincount(torch.tensor([int(r['label_id']) for r in rows if r['split']=='train']),minlength=124)
logprior=(counts/counts.sum()).log()
def scores(h,x):
 head=CountryHead(768,124);head.load_state_dict(h);head.eval()
 with torch.inference_mode():return head(x)
def metric(logits):
 m=rank_report(logits.topk(5,dim=1).indices,y,labels,support)[0]
 return {k:m[k] for k in ('top1_accuracy','top5_accuracy','macro_f1_supported')}
result={'validation_only':True,'no_training':True,'device':'cpu','seeds':[]}
for seed in (406,407,408):
 d=run/f'seed_{seed}'
 b=baseline/f'seed_{seed}'
 reference_sha=sha(b/'inference.pt')
 bundle=load(d/'inference.pt');merged=load(d/'merged.pt')
 config=json.loads((run/'experiment.json').read_text())['config']
 stages_delta=[];stages_head=[];member_checks=[]
 for cap in config['caps']:
  ds=[];hs=[]
  for branch in (0,1):
   p=d/f'members/cap_{cap}_member_{branch}/finetune/best.pt'
   s=load(p);meta=json.loads((p.parent/'training_complete.json').read_text())
   assert sha(p)==meta['checkpoint_sha256']
   ds.append(lora_deltas(s['adapters'],config['lora']));hs.append(s['head'])
   member_checks.append({'cap':cap,'branch':branch,'chosen_epoch':s['epoch'],
      'ema_updates':s['ema_updates'],'sha256_verified':True})
  stages_delta.append(average_states(ds));stages_head.append(average_states(hs))
 seed_everything(seed,True)
 anchor={k:v.detach().clone() for k,v in CountryHead(768,124).state_dict().items()}
 old=merged['selected']['old_weight']
 zero={k:torch.zeros_like(v) for k,v in stages_delta[0].items()}
 delta=recursive_average(zero,stages_delta,old)
 head=recursive_average(anchor,stages_head,old)
 discrepancies={'reconstructed_delta_vs_merged':state_diff(delta,merged['deltas']),
   'reconstructed_head_vs_merged':state_diff(head,merged['head']),
   'merged_delta_vs_inference':state_diff(merged['deltas'],bundle['deltas'])}
 crt=load(d/'classifier/best.pt')
 discrepancies['classifier_best_vs_inference']=state_diff(crt['head'],bundle['head'])
 # BLAS thread count can alter float32 BA products by a few final bits.
 assert all(value<=1e-6 for value in discrepancies.values()),discrepancies
 ref=load(b/'inference.pt')
 xb=torch.from_numpy(np.load(b/'features/global.npy',mmap_mode='r')[ids].copy())
 xs=torch.from_numpy(np.load(d/'features/global.npy',mmap_mode='r')[ids].copy())
 validation={}
 validation['baseline_head_baseline_features']=metric(scores(ref['head'],xb))
 validation['baseline_head_soup_features']=metric(scores(ref['head'],xs))
 validation['soup_head_baseline_features']=metric(scores(bundle['head'],xb))
 validation['soup_head_pretrained_features']=metric(scores(bundle['head'],xf))
 validation['merged_head_soup_features']=metric(scores(merged['head'],xs))
 raw=scores(bundle['head'],xs)
 validation['soup_selected_classifier_raw']=metric(raw)
 # A fixed validation-only diagnostic, not a new inference policy or a tau=.5 retraining.
 validation['diagnostic_add_half_logprior']=metric(raw+.5*logprior)
 random_weight=old**len(config['caps'])
 without_random={k:(merged['head'][k]-random_weight*anchor[k])/(1-random_weight) for k in head}
 validation['diagnostic_remove_random_head_anchor']=metric(scores(without_random,xs))
 last=load(d/'classifier/last.pt')
 ema_head={k.removeprefix('head.'):v for k,v in last['ema']['shadow'].items()}
 validation['classifier_last_raw']=metric(scores(last['head'],xs))
 validation['classifier_last_ema']=metric(scores(ema_head,xs))
 warm=load(b/'warmup/best.pt')
 validation['baseline_full_train_warmup_pretrained']=metric(scores(warm['model'],xf))
 feature_sim={'soup_vs_baseline_mean_cosine':float((xs*xb).sum(1).mean()),
  'soup_vs_pretrained_mean_cosine':float((xs*xf).sum(1).mean()),
  'baseline_vs_pretrained_mean_cosine':float((xb*xf).sum(1).mean())}
 result['seeds'].append({'seed':seed,'merge_candidates':merged['lambda_validation'],
  'old_weight':old,'random_head_anchor_weight':random_weight,'member_checks':member_checks,
  'merge_max_abs_errors':discrepancies,'classifier_chosen_epoch':crt['epoch'],
  'validation':validation,'feature_similarity':feature_sim,
  'baseline_bundle_before_after_sha256_unchanged':reference_sha==sha(b/'inference.pt')})
result['frozen_probe_existing_results']={}
for directory in (frozen.parent,frozen.parent.parent):
 result['frozen_probe_existing_results'][str(directory)]=[p.name for p in directory.iterdir()]
print(json.dumps(result))
'''

if __name__=='__main__':
    import os
    code=('import json,subprocess,os; env=dict(os.environ,CUDA_VISIBLE_DEVICES="",'
          'PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2"); '
          'p=subprocess.run(["/datastore/binhvp/DinhThienPhuc/envs/foundation_v3/bin/python","-c",'
          +repr(DIAGNOSTIC)+'],capture_output=True,text=True,env=env,timeout=150); '
          'assert p.returncode==0,p.stderr; print(p.stdout.strip().splitlines()[-1])')
    result,attempts=query(code)
    folder=ROOT/'outputs/lt_soups_237631_implementation_audit_20261203_134014'
    path=folder/'numerical_validation_audit.json'
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'path':str(path),'seeds':[{
        'seed':s['seed'],'merge_max_abs_errors':s['merge_max_abs_errors'],
        'classifier_chosen_epoch':s['classifier_chosen_epoch'],
        'validation':s['validation'],'feature_similarity':s['feature_similarity']}
        for s in result['seeds']]},ensure_ascii=False))
