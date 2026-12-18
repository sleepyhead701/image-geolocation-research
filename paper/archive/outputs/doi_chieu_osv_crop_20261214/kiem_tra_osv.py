"""Tái tính từ các bảng dự đoán đã lưu. Không gọi HPC, không huấn luyện.
Chạy với Python 3 + NumPy. Nơi lấy dữ liệu nằm ở thư mục analysis/doi_chieu_co_che_20261214.
"""
import csv,json,hashlib
from pathlib import Path
from collections import Counter
import numpy as np
out=Path(__file__).resolve().parent
root=out.parents[1]
folder=root/'analysis/doi_chieu_co_che_20261214'
p2=folder/'learned_local_20261214_133200'
p1=folder/'discriminative_local_20261213_154254'
adv=folder/'candidate_study_20261212_154729/adaptive'
nat=folder/'osv_native_repair_20261120_212429'
ext=folder/'external_osv5m_eval_repaired_20261119_214913'
osvd=folder/'osv100k_data_repair_20261120_212429'
sp=root/'artifacts/streetclip_visual_split_20261110'
rep=root/'analysis/report_after_xai_20261211'
def rd(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def scalar(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    raise ValueError(type(v))
seeds=[406,407,408]
labels=rd(sp/'labels.json')
ids={c:i for i,c in enumerate(labels)}
M=len(labels)
assert M==124
results={}
hashes={}
classrows=[]
def index_data(meta,group):
    paths=[r['relative_path'] for r in meta]
    truth=np.array([ids[r['label']] for r in meta])
    assert len(paths)==len(set(paths))
    assert all(r[group] for r in meta)
    return paths,truth,[r[group] for r in meta]
def read_pred(path,paths,y):
    raw=rows(path)
    hashes[str(path.relative_to(root))]=sha(path)
    by={r['relative_path'].removeprefix('osv_test/'):r for r in raw}
    assert len(by)==len(raw)==len(paths) and set(by)==set(paths),path
    rg=[by[p] for p in paths]
    assert all(x['true_label']==labels[i] for i,x in zip(y,rg)),path
    a=np.array([[ids[t] for t in json.loads(x['top5_labels'])] for x in rg])
    assert a.shape==(len(paths),5) and all(len(set(v))==5 for v in a)
    assert all(x['predicted_label']==labels[i] for x,i in zip(rg,a[:,0]))
    return a
def collect(paths,y,src):
    return np.stack([read_pred(src(s),paths,y) for s in seeds])
def cts(y):
    return np.bincount(y,minlength=M)
def f1(y,z):
    return 2*cts(y[y==z])/np.maximum(1,cts(y)+cts(z))
def metrics(y,a):
    keep=cts(y)>0
    macro=np.array([f1(y,z[:,0])[keep].mean() for z in a])
    hit=(a==y[None,:,None]).any(2)
    return {'macro':100*macro.mean(),'sd':100*macro.std(ddof=1),'macro_per_seed':100*macro,
            'top1':100*(a[:,:,0]==y).mean(),'top5':100*hit.mean(),
            'macroR5':100*np.mean([np.mean(cts(y[v])[keep]/cts(y)[keep]) for v in hit])}
def clustered(net,groups,ndraw=4000):
    # Ratio of paired totals across resampled whole groups. Seeds averaged within image.
    _,i=np.unique(groups,return_inverse=True)
    vals=np.bincount(i,weights=net); sizes=np.bincount(i)
    rng=np.random.default_rng(20261214)
    samples=[]
    for _ in range(ndraw//80):
        b=rng.integers(len(vals),size=(80,len(vals)))
        samples.extend(100*vals[b].sum(1)/sizes[b].sum(1))
    return np.quantile(samples,[.025,.975])
def paired(y,base,after,name='',groups=None,add_classes=False):
    x,z=base[:,:,0],after[:,:,0]
    fixed=(x!=y)&(z==y); harmful=(x==y)&(z!=y)
    wrong=(x!=z)&(x!=y)&(z!=y)
    delta=100*np.array([f1(y,b)-f1(y,a) for a,b in zip(x,z)])
    keep=cts(y)>0
    diff=delta[:,keep].mean(1)
    k=keep.sum()
    ret={'fixed':fixed.sum(),'harmed':harmful.sum(),'wrong_wrong':wrong.sum(),'changed':(x!=z).sum(),
        'per_seed_fx':fixed.sum(1),'per_seed_hm':harmful.sum(1),'net_pp':100*(fixed.mean()-harmful.mean()),
        'delta_macro':diff.mean(),'delta_macro_per_seed':diff,'unique_images_changed':(x!=z).any(0).sum(),
        'fixed_all3':fixed.all(0).sum(),'harmed_all3':harmful.all(0).sum()}
    if groups is not None:ret['ci_top1_pp']=clustered(fixed.mean(0)-harmful.mean(0),groups)
    mu=delta.mean(0)
    ret['n_positive_labels']=((mu>1e-10)&keep).sum()
    ret['n_negative_labels']=((mu< -1e-10)&keep).sum()
    ret['contribution_le2_test']=mu[keep&(cts(y)<=2)].sum()/k
    ret['delta_without_le2_test']=mu[cts(y)>2].mean()
    ret['main_contributions']={labels[i]:mu[i]/k for i in np.argsort(-np.abs(mu))[:6] if keep[i] and abs(mu[i])>1e-10}
    if add_classes:
        for i in np.where(keep)[0]:
            classrows.append([name,labels[i],int(cts(y)[i]),round(mu[i],6),round(mu[i]/k,6),fixed[:,y==i].sum(),harmful[:,y==i].sum()])
    return ret
def addpair(tag,data,before,after,y,groups=None,classes=False):
    results[tag]=dict(before=metrics(y,data[before]),after=metrics(y,data[after]),
                      pairs=paired(y,data[before],data[after],tag,groups,classes))

osv=p2/'osv'
cr=folder/'crop_contribution_20261214_141600'
cfg=rd(osv/'selection_sealed_before_test.json')
complete=rd(osv/'complete.json')
proof=rd(osv/'all_seeds_sealed_before_test.json')
assert cfg==complete['selection'] and cfg['all_three_seeds_sealed'] and not cfg['test_used_for_selection']
assert proof['selection_sha256']==sha(osv/'selection_sealed_before_test.json')
assert complete['old_inputs_unchanged'] and complete['all_three_seeds_complete'] and not complete['test_used_for_selection']
assert rd(p2/'complete.json')['osv_spatial_subset_complete']
def write_rows(path,rows):
    with (out/path).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paired_ci(y,groups,preds,comps,draws=4000):
    # Whole sequences resampled with replacement. One weight per image, shared by arms and seeds.
    seq,gid=np.unique(groups,return_inverse=True)
    ns=len(seq)
    k=cts(y)>0
    rng=np.random.default_rng(20261214)
    z={k:a[:,:,0] for k,a in preds.items() if any(k in c for c in comps)}
    fixed={k:[v==y for v in a] for k,a in z.items()}
    draws_out={n:np.empty((draws,3)) for n in z}
    t5={k:(a==y[None,:,None]).any(2).mean(0) for k,a in preds.items() if k in z}
    for j in range(draws):
        weights=np.bincount(rng.integers(0,ns,ns),minlength=ns)[gid].astype(float)
        support=np.bincount(y,weights=weights,minlength=M)
        valid=support>0
        total=support.sum()
        for name,vv in z.items():
            scores=correct=0.
            for v,ok in zip(vv,fixed[name]):
                tp=np.bincount(y[ok],weights=weights[ok],minlength=M)
                den=support+np.bincount(v,weights=weights,minlength=M)
                scores+=(2*tp[valid]/den[valid]).mean()
                correct+=tp.sum()/total
            draws_out[name][j]=np.array([scores/3,correct/3,(weights*t5[name]).sum()/total])*100
    return {b+'_vs_'+a:dict(zip(['macro','top1','top5'],np.quantile(draws_out[b]-draws_out[a],[.025,.975],axis=0).T)) for a,b in comps}
def do_osv():
    meta=rows(osvd/'dimensions_sequence.csv');paths,y,groups=index_data(meta,'sequence')
    assert len(paths)==10000 and len(set(groups))==7809 and (cts(y)>0).sum()==113
    assert all(ids[r['label']]==int(r['label_id']) for r in rows(osvd/'country_counts.csv'))
    n=np.array([int(r['osv_train']) for r in rows(osvd/'country_counts.csv')])
    preds={};summ=[];perseed=[];masks=[];pairs={};coh={}
    for s in seeds:
        recipe=rd(osv/f'seed_{s}/inference_recipe.json')
        assert recipe['hyperparameters']=={k:r[str(s)] for k,r in cfg['per_arm_seed'].items()}
        e10=rd(osv/f'seed_{s}/E10_selective/test_mask_summary.json')
        assert not e10['labels_used_for_mask'] and e10['images_reranked']==e10['gate_images_evaluated']
        masks.append(e10['images_reranked'])
    key=lambda v:'U9' if v=='E9_uniform_gate_control' else ('R0' if v=='E0_retuned' else v.split('_')[0])
    for t in complete['results']:
        arm=t['variant'];id=key(arm)
        p=collect(paths,y,lambda s:osv/f'seed_{s}'/arm/'test/predictions.csv')
        preds[id]=p
        stats=metrics(y,p)
        for field,kw in [('top1','top1_accuracy_mean'),('top5','top5_accuracy_mean'),('macro','macro_f1_supported_mean'),('sd','macro_f1_supported_std')]:
            assert abs(stats[field]-100*t[kw])<1e-6,(arm,field)
        measures=[]
        for j,v in enumerate(p):
            score=f1(y,v[:,0])*100.
            row={'top1':100*np.mean(v[:,0]==y),'top3':100*(v[:,:3]==y[:,None]).any(1).mean(),
                 'top5':100*(v==y[:,None]).any(1).mean(),'macro':score[cts(y)>0].mean(),'weighted':(score*cts(y)).sum()/len(y)}
            perseed.append(dict(arm=arm,seed=seeds[j],**row));measures.append(row)
        summ.append(dict(arm=arm,**{f:np.mean([r[f] for r in measures]) for f in measures[0]},sd_macro=stats['sd'],macro_recall5=stats['macroR5']))
    assert np.array_equal(preds['E0'],preds['R0'])
    assert np.all((preds['E0']==preds['E10']).all(2)|(preds['E9']==preds['E10']).all(2))
    comps=[('E0','E8'),('E6','E8'),('U9','E9'),('E9','E10'),('E0','E10')]
    for a,b in [('E0',v) for v in ['E6','E7','E8','E9','E10','U9']]+comps[1:-1]+[('E8','E9'),('E5','E8')]:
        base=preds[a];new=preds[b];name=b+'_vs_'+a
        t=paired(y,base,new,name,None,True)
        u,v=[(p==y[None,:,None]).any(2) for p in (base,new)]
        t.update(top5_added=(~u&v).sum(),top5_lost=(u&~v).sum(),delta_top5=100*(v.mean()-u.mean()))
        pairs[name]=t
    for lo,hi in [(1,19),(20,99),(100,499),(500,100000)]:
        mask=(cts(y)>0)&(n>=lo)&(n<=hi)
        coh[str(lo)]={'classes':mask.sum(),'images':cts(y)[mask].sum(),**{v:100*np.mean([f1(y,z[:,0])[mask] for z in preds[v]]) for v in ['E0','E6','E8','E9','E10']}}
    write_rows('osv_tong_hop.csv',summ);write_rows('osv_theo_seed.csv',perseed)
    print('OSV validated',len(hashes),flush=True)
    results['osv']={'summary':summ,'paired':pairs,'E10_examples':masks,'cohorts_by_OSV_train':coh,'selected':cfg['selected_method'],'per_seed':perseed,
             'selected_on_val':cfg['validation_summary']}
    (out/'osv.json').write_text(json.dumps(results['osv'],default=scalar,ensure_ascii=False,indent=2),encoding='utf-8')
    results['osv']['bootstrap95']=paired_ci(y,groups,preds,comps)
    (out/'osv.json').write_text(json.dumps(results['osv'],default=scalar,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'osv_theo_lop.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['comparison','label','test_support','delta_f1_pp','contribution_macro_pp','fixed_across_3_seeds','harmed_across_3_seeds']);w.writerows(classrows)
    (out/'osv_sha256.json').write_text(json.dumps(hashes,indent=2),encoding='utf-8')
if __name__=='__main__':do_osv()

