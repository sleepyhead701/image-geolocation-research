from pathlib import Path
import json
from statistics import mean
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))
g=read('outputs/danh_gia_huong_cong_bo_20261212/doi_chieu.json')
a=read('analysis/report_after_xai_20261211/independent_osv_audit.json')['results']
result={}
def calculate(key,n,pairs):
    assert len(pairs)==3 and all(abs(x[2]-y[2])<1e-7 for x,y in pairs)
    before,after=([mean(x[i][m] for x in pairs) for m in range(3)] for i in [0,1])
    net=sum(round(n*z[1]/100)-round(n*x[1]/100) for x,z in pairs)
    gap=sum(round(n*x[2]/100)-round(n*x[1]/100) for x,z in pairs)
    result[key] = dict(n=n,global_mean_percent=before,rerank_mean_percent=after,
     delta_pp=[y-x for x,y in zip(before,after)],delta_f1_by_seed_pp=[y[0]-x[0] for x,y in pairs],net_correct_pooled=net,
     in_top5_but_initially_wrong_pooled=gap,ratio_percent=100*net/gap,net_per_10000=10000*net/(n*3))
calculate('GeoGuessr',7504, list(zip(g['per_seed']['G'],g['per_seed']['GL'])))
for n,k in [(10000,'OSV_only'),(167048,'GeoGuessr_to_OSV')]:
    pairs=[]
    for seed in (406,407,408):
        row=[]
        for tag in ('global','rerank'):
            p, = [v for v in a if v['samples']==n and 'seed_'+str(seed)+'/' in v['path'] and tag+'/metrics.json' in v['path']]
            assert p['status']=='passed' and p['supported_labels']==113 and not p['mismatches']
            row.append([p['recomputed'][key]*100 for key in ('macro_f1_supported','top1_accuracy','top5_accuracy')])
        pairs.append(row)
    calculate(k,n,pairs)
data = {'seeds':[406,407,408],'columns':['macro_f1_supported','top1_accuracy','top5_accuracy'],'results':result,'note':'Three runs on the same images. Ratio = net gain in correct predictions divided by initial errors with true class in the locked Top-5. Descriptive only.'}
Path('outputs/chien_luoc_nghien_cuu_20261213/doi_chieu_hai_bo_du_lieu.json').write_text(json.dumps(data,indent=2),encoding='utf-8')
print(json.dumps(result))