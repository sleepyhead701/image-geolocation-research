"""Chạy bằng Python 3.9+ trong thư mục bản đánh giá, không cần GPU.
Chỉ đọc dữ liệu đã lưu trong dự án, ghi doi_chieu.json bên cạnh script.
"""
from pathlib import Path
import json, csv, statistics, hashlib
from collections import Counter

out = Path(__file__).resolve().parent
root = out.parents[1]
def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))

src = root / 'artifacts/streetclip_visual_split_20261110'
hpc = root / 'output/nckh_bo_sung_sau_XAI_20261211/Bang_chung_doi_chieu/Metric_va_tong_hop_goc_HPC.json'
slurm = root / 'artifacts/slurm_status_20261212/results_and_logs.json'
diag = root / 'outputs/phan_tich_huong_nghien_cuu_20261212/phan_tich_loi.json'
m = read(hpc)['contents']
f = read(slurm)['files']
d = read(diag)
summary = read(src/'summary.json')
manifest = src/'manifest.csv'
with manifest.open(encoding='utf-8-sig') as stream:
    rows = list(csv.DictReader(stream))
cnt = {split: Counter(x['label'] for x in rows if x['split']==split) for split in ('train','val','test')}
assert summary['split_counts']=={s:sum(c.values()) for s,c in cnt.items()}
sizes = Counter((int(x['width']),int(x['height'])) for x in rows if x['split']=='test')
(w,h),number = sizes.most_common(1)[0]
a,b = round(w*.65),round(h*.65)
g = min(672/w,294/h)
r = min(336/a,336/b)
seeds = [406,407,408]
bands = ['1-19','20-99','100-499','500+']
cols = ['Macro-F1','Top-1','Top-5']+bands
def find(records,tail):
    matches = [v for k,v in records.items() if k.endswith(tail)]
    assert len(matches)==1,tail
    return matches[0]
def to_array(z):
    assert z['samples']==7504 and z['evaluated_labels']==111
    assert z['manifest_sha256']==summary['manifest_sha256']
    c = z['cohorts_by_unique_image_count']
    return [100*x for x in [z['macro_f1_supported'],z['top1_accuracy'],z['top5_accuracy']]+[c[k]['macro_f1_supported'] for k in bands]]
models = {key:[to_array(find(m,f'full_train/seed_{s}/{name}/test/metrics.json')['data']) for s in seeds]
          for key,name in [('G','ltsoups_global'),('GL','ltsoups_rerank')]}
models['GLD'] = [to_array(find(f,f'uniform_dense/seed_{s}/uniform_dense/test/metrics.json')) for s in seeds]
assert all(i[2]==j[2]==k[2] for i,j,k in zip(*models.values()))
def describe(mat):
    return {op.__name__:dict(zip(cols, map(op,zip(*mat)))) for op in [statistics.mean,statistics.stdev]}
stats = {name:describe(mat) for name,mat in models.items()}
err = d['metrics_percent']
assert abs(err['all']['mean']['uniform_macro']-stats['GLD']['mean']['Macro-F1'])<1e-7
count = {k:err[k]['supported_classes'] for k in bands}
assert sum(count.values())==len(cnt['test'])
deltas = {}
for cur,prev in [('GL','G'),('GLD','GL'),('GLD','G')]:
    diff = [[x-y for x,y in zip(u,v)] for u,v in zip(models[cur],models[prev])]
    mean = describe(diff)['mean']
    parts = {k:mean[k]*count[k]/sum(count.values()) for k in bands}
    assert abs(sum(parts.values())-mean['Macro-F1'])<1e-7
    deltas[cur+'-'+prev] = dict(per_seed_macro_pp=[z[0] for z in diff],mean_pp=mean,contribution_macro_pp=parts)
def errors(block):
    data = err[block]
    inside,miss = [sum(t[k] for t in data['per_seed']) for k in ('correct_rank2_5','miss')]
    return dict(by_image_recall5=data['mean']['top5'],by_class_recall5=data['mean']['coverage_macro'],
                incorrect_in_pool=inside,miss=miss,share_in_pool=100*inside/(inside+miss))
external = list(csv.DictReader(find(m,'external_osv5m_eval_repaired_20261119_214913/test_mean_std.csv')['data'].splitlines()))
idxpath = root/'analysis/report_after_xai_20261211'
idx = read(idxpath/'paired_inputs_index.json')
total = cnt['train']+cnt['val']+cnt['test']
testmap = {x['relative_path']:x['label'] for x in rows if x['split']=='test'}
upper = {}
for group,numbers in [('all',total),('source_1_19',total),('train_1_19',cnt['train']),('train_20_99',cnt['train'])]:
    selected = [y for y in cnt['test'] if group=='all' or (20<=numbers[y]<100 if group.endswith('20_99') else numbers[y]<20)]
    n = sum(cnt['test'][y] for y in selected)
    upper[group] = dict(labels=len(selected),images=n,per_seed=[])
    zeros = set(selected)
    for j,s in enumerate(seeds):
        info = idx[f'full_train/{s}']
        csvpath = idxpath/'paired_inputs'/info['predictions']
        assert hashlib.sha256(csvpath.read_bytes()).hexdigest()==info['predictions_sha256']
        with csvpath.open(encoding='utf-8-sig') as stream:
            preds = list(csv.DictReader(stream))
        assert len(preds)==7504 and {p['relative_path']:p['true_label'] for p in preds}==testmap
        hits = Counter(p['true_label'] for p in preds if p['true_label'] in json.loads(p['top5_labels']))
        tp = Counter(p['true_label'] for p in preds if p['true_label']==p['predicted_label'])
        calls = Counter(p['predicted_label'] for p in preds)
        r5 = [hits[y]/cnt['test'][y] for y in selected]
        zeros -= set(hits.keys())
        ma5 = 100*statistics.mean(r5)
        mf = 100*statistics.mean(2*tp[y]/(cnt['test'][y]+calls[y]) for y in selected)
        if group in ('all','source_1_19'):
            key = 'all' if group=='all' else '1-19'
            assert abs(ma5-err[key]['per_seed'][j]['coverage_macro'])<1e-6
            assert abs(mf-err[key]['per_seed'][j]['full_macro'])<1e-6
        upper[group]['per_seed'].append(dict(recall5_macro=ma5,macro_f1_GL=mf,
            recall5_micro=100*sum(hits[y] for y in selected)/n,
            macro_f1_upper_bound_ignoring_FP=100*statistics.mean(2*q/(1+q) for q in r5)))
    upper[group]['missed_all_seeds'] = sorted(zeros)
    upper[group]['mean']={k:statistics.mean(o[k] for o in upper[group]['per_seed']) for k in upper[group]['per_seed'][0]}
for k,delta in deltas.items():
    delta['delta_supported_classes_20_plus_pp'] = (111*delta['mean_pp']['Macro-F1']-24*delta['mean_pp']['1-19'])/87
res = dict(verified_from_paired_GL=upper,seeds=seeds,columns_percent=cols,per_seed=models,stats_percent=stats,deltas=deltas,
    shape=dict(wh=[w,h],n=number,global_content=[round(g*w),round(g*h)],crop_wh=[a,b],
               tile_content=[round(a*r),round(b*r)],tile_padding_percent=100*(1-round(r*b)/336),
               crop_global_linear_scale=r/g),
    split=summary['split_counts'],labels=summary['class_coverage'],n_singleton_test=sum(n==1 for n in cnt['test'].values()),
    n_singleton_train=sum(n==1 for n in cnt['train'].values()),n_test_without_val=len(cnt['test'].keys()-cnt['val'].keys()),
    band_n=count,geo_independence_verified=summary['geographic_independence_verified'],
    from_saved_rank_analysis={k:errors(k) for k in ['all']+bands},
    rare_missed_all_3=d['rare_images_missing_all_3'],
    external_old_release_percent={t['variant']:[100*float(t[k+'_mean']) for k in ['macro_f1_supported','top1_accuracy']] for t in external},
    sha256={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (hpc,slurm,manifest,diag,src/'summary.json')})
for p in (hpc,slurm,manifest):
    k = str(p.relative_to(root))
    assert res['sha256'][k]==d['source_check'][k.replace('/','\\')]
(out/'doi_chieu.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf-8')
print('OK')

