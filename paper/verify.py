"""Run from any directory using Python 3.11+ to check the paper tables."""
import csv,hashlib,io,json,sys
from pathlib import Path
base=Path(__file__).resolve().parent
root=base/'archive'
tables=base/'tables'
def get(rel):
    return json.loads((root/rel).read_text(encoding='utf-8-sig'))
def write(name,rows):
    path=tables/name
    out=io.StringIO(newline='')
    w=csv.DictWriter(out,fieldnames=rows[0].keys(),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if '--write' in sys.argv:
        path.write_bytes(out.getvalue().encode('utf-8'))
    if path.read_bytes()!=out.getvalue().encode('utf-8'):
        raise ValueError(f'Unexpected table contents: {name}')
    print(f'{name}: {len(rows)} rows OK')
def pct(value):
    return '' if value is None else format(100*float(value),'.6f')
def metrics(row,mean,sd):
    for key in ('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99'):
        row[key+'_pct']=pct(mean[key])
        row[key+'_sd_pp']=pct(sd.get(key))
    return row
old='analysis/results_compact_20261211/workbook_data.json'
wb=get(old)
rows=[]
for group in ['geo','benchmark','osv']:
    for r in wb[group]:
        row=dict(scope=group,job=r['job'],method=r['id'],variant=r['variant'],test_images=r.get('samples') or 7504,
                 runs=r['seeds'],description=r['name'],note=r.get('note',''),source=old,record=group+'/'+r['id'])
        rows.append(metrics(row,r['mean'],r['sd']))
write('through_11_dec.csv',rows)
write('benchmark.csv',[x for x in rows if x['scope']=='benchmark'])
seeds=[]
for r in wb['seed_records']:
    seeds.append(dict(path=r['path'],samples=r.get('samples'),labels=r.get('supported_labels'),audit=r.get('status'),
                      **{k+'_pct':pct(v) for k,v in r.get('recomputed',{}).items()}))
seed_cols=dict.fromkeys(dict.fromkeys(k for r in seeds for k in r),'')
write('audit_per_run.csv',[{**seed_cols,**r} for r in seeds])
recent=[]
def add(job,mode,file,doc,record=''):
    for x in doc['results']:
        row=dict(scope='osv' if mode=='osv' else 'geo',job=job,method=mode,variant=x['variant'],test_images=x['test_images'],
                 runs=x['runs'],description=mode,note='selected baseline' if mode=='adaptive' and x['variant']=='B1_top10' else '',
                 source=file,record=record or 'results')
        recent.append(metrics(row,{k[:-5]:v for k,v in x.items() if k.endswith('_mean')},
                                  {k[:-4]:v for k,v in x.items() if k.endswith('_std')}))
job_ids={'uniform_dense':369705,'xai_dense':369707,'clahe':387106,'uniform_clahe':387108,'adaptive':381644,
         'ranking':381646,'combined':381648}
for path,key in [('artifacts/slurm_status_20261212/results_and_logs.json','files'),
                 ('artifacts/job_status_checks/status_20261213_122713.json','outputs')]:
    for rec,val in get(path)[key].items():
        if rec.endswith('/complete.json'):
            name=rec.split('/')[-2]
            add(job_ids[name],name,path,val,key+'/'+rec)
for job,mode,file in [(391711,'early','discriminative_local_20261213_154254/complete.json'),
                      (405100,'geo','learned_local_20261214_133200/complete_geo.json'),
                      (405100,'osv','learned_local_20261214_133200/complete_osv.json')]:
    path='artifacts/'+file
    add(job,mode,path,get(path))
write('after_report.csv',recent)
baseline=[r for r in recent if r['note']=='selected baseline']
assert len(baseline)==1 and round(float(baseline[0]['macro_f1_supported_pct']),4)==65.7275
crop=get('artifacts/crop_contribution_20261214_141600/complete.json')
paired=[]
for split,views in crop['results'].items():
    for key,view in views.items():
        for seed,data in view['per_seed'].items():
            r=data['E1_to_E2']['all']
            paired.append(dict(job=405558,split=split,scope=key,seed=seed,**r))
write('vn_th.csv',paired)
slurm=list(csv.DictReader((tables/'slurm.csv').open(encoding='utf8')))
assert len({j['JobID'] for j in slurm})==len(slurm)
jobs={r['JobID'] for r in slurm if r['State']=='COMPLETED'}
assert all(str(x['job']) in jobs for x in recent+paired)
assert '379557' not in [str(x['job']) for x in recent]
assert sum(x['wrong_to_correct'] for x in paired if x['scope']=='top10' and x['split']=='test')==3
assert sum(x['correct_to_wrong'] for x in paired if x['scope']=='top10' and x['split']=='test')==6
if '--write' not in sys.argv:
    manifest=list(csv.DictReader((base/'manifest.csv').open(encoding='utf8')))
    for r in manifest:
        path=base/r['file']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('Checksum mismatch: '+str(path))
    print(f'{len(manifest)} files verified')
