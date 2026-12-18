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
def dims(meta):
    sizes=Counter((int(r['width']),int(r['height'])) for r in meta)
    def geom(w,h):
        a,b=round(.65*w),round(.65*h)
        g=min(672/w,294/h);c=min(336/a,336/b)
        return {'width':w,'height':h,'n':sizes[w,h],'global':[round(w*g),round(h*g)],
                'local':[round(a*c),round(b*c)],'crop_rel_to_global':c/g,'padding_pct':100*(1-round(a*c)*round(b*c)/336**2)}
    return [geom(*wh) for wh,n in sizes.most_common()[:9]]
def gate_study(dataset,paths,y,grp,e0):
    d=p2/dataset
    if not (d/'complete.json').is_file():return
    complete=rd(d/'complete.json')
    select=rd(d/'selection_sealed_before_test.json')
    assert not select['test_used_for_selection'] and not complete['test_used_for_selection'] and complete['all_three_seeds_complete']
    selected=select['selected_method']
    res={'selected_by_val':selected,'results':{},'paired':{}}
    data={}
    for entry in complete['results']:
        name=entry['variant']
        if not (d/'seed_406'/name/'test/predictions.csv').is_file():continue
        p=collect(paths,y,lambda s:d/f'seed_{s}'/name/'test/predictions.csv')
        stats=metrics(y,p)
        for field,full in [('top1','top1_accuracy_mean'),('top5','top5_accuracy_mean'),('macro','macro_f1_supported_mean')]:
            assert abs(stats[field]-entry[full]*100)<1e-6,(dataset,name,field)
        res['results'][name]=stats
        data[name]=p
    if e0 is not None:assert np.array_equal(e0,data['E0_baseline'])
    for name,p in data.items():
        if name=='E0_baseline':continue
        res['paired'][name]=paired(y,data['E0_baseline'],p,dataset+'_'+name,grp if name in [selected,'E9_full','E10_selective'] else None,True)
    res['paired']['weights_vs_forced_uniform']=paired(y,data['E9_uniform_gate_control'],data['E9_full'])
    res['paired']['selective_vs_full']=paired(y,data['E9_full'],data['E10_selective'])
    res['configs']={key:{s:{k:t[k] for k in ('gamma','beta','retain_lme','epoch','policy','threshold','train_top10_covered','train_total','model_parameters') if k in t} for s,t in v.items()} for key,v in select['per_arm_seed'].items() if key[:2] in ['E6','E7','E8','E9'] or key.startswith('E10')}
    results[dataset+'_gates']=res
def two_only(y,a,b,groups):
    # Keep the global first two. Compare their positions in the final ordering.
    # b must rank the ENTIRE starting top5. This cannot be inferred from a top10-truncated result.
    assert np.array_equal(np.sort(a,axis=2),np.sort(b,axis=2))
    c=a.copy()
    flip=np.argmax(b==a[:,:,1:2],2)<np.argmax(b==a[:,:,0:1],2)
    c[:,:,:2]=np.where(flip[:,:,None],a[:,:,1::-1],a[:,:,:2])
    return {'score':metrics(y,c),'vs_global':paired(y,a,c,groups=groups),'vs_rerank5':paired(y,b,c,groups=groups)}
def opportunity_stats(y,a,b):
    assert np.array_equal(np.sort(a,2),np.sort(b,2))
    r=np.where((a==y[None,:,None]).any(2),(a==y[None,:,None]).argmax(2)+1,6)
    keep=(b[:,:,0]==y)
    return {str(i):[int((r==i).sum()),int((keep&(r==i)).sum())] for i in range(1,7)}
def comparison(y,data):
    w={}
    for m in ['nat','ext']:
        a,b=[data[m+t] for t in ('global','rerank')]
        w[m]=opportunity_stats(y,a,b)
    a,b=data['natglobal'],data['extglobal']
    same_pred=(a[:,:,0]==b[:,:,0])
    common_hit=((a==y[None,:,None]).any(2)&(b==y[None,:,None]).any(2))
    for name,mask in [('common',common_hit),('same_leader',common_hit&same_pred)]:
        # Align by both image ID and seed number for this descriptive check.
        orig=(a[:,:,0]==y)
        for tag,mask2 in [('both_correct',mask&orig&(b[:,:,0]==y)),('both_wrong',mask&~orig&(b[:,:,0]!=y))]:
            w[name+'_'+tag]={'n':mask2.sum()}
            for m in ['nat','ext']:
                now=(data[m+'rerank'][:,:,0]==y)
                w[name+'_'+tag][m+'_changed_correctness']=((now!=orig)&mask2).sum()
    return w

def pair_mechanics(paths,order,scores):
    conf=rd(root/'configs/current_best_baseline.json')['seeds']
    outp=[]
    for si,s in enumerate(seeds):
        e=rd(p1/f'seed_{s}/pair_evidence_cases.json')
        learned=rd(p2/f'geoguessr/seed_{s}/learned_pair_evidence_cases.json')
        assert e['paths']==learned['relative_paths']==paths[:64]
        P=order[si,:64,:10]
        assert P.tolist()==learned['candidates']
        assert [[labels[c] for c in row] for row in P]==e['candidate_labels']
        z=np.asarray(e['crop_logits'],float)
        assert np.allclose(z,np.asarray(learned['logits']),atol=.0001)
        s0=np.take_along_axis(scores[si,:64],P,axis=1).astype(float)
        lam=conf[str(s)]['local_weight']
        top=np.argsort(-s0,axis=1,kind='stable')[:,:2]
        ii=np.arange(len(P))
        a,b=top.T
        ex=np.exp(z)
        pm=ex/ex.sum(1,keepdims=True)
        A,B=pm[ii,:,a],pm[ii,:,b]
        drops=lam*(np.log1p(-B)-np.log1p(-A))
        base=s0-lam*np.log(ex.mean(1))
        for j in range(4):
            new=base+lam*np.log(np.delete(ex,j,axis=1).mean(1))
            assert np.max(np.abs(drops[:,j]-(s0[ii,a]-s0[ii,b]-new[ii,a]+new[ii,b])))<1e-9
        mx=A.argmax(1)
        md=drops.argmax(1)
        res={'seed':s,'winner_mass_choice_diff_from_contrast':(mx!=md).sum(),'winner_mass_target_favors_rival':(drops[ii,mx]<0).sum()}
        # Proposed symmetric pair gate. All ones must preserve every candidate rank of E0.
        L=np.log(ex.mean(1))
        q_all=base+lam*(L[:,:,None]-L[:,None,:]).mean(axis=2)
        eps=np.abs(q_all-s0+lam*L.mean(1,keepdims=True)).max()
        assert eps<1e-10 and np.array_equal(np.argsort(-s0,axis=1),np.argsort(-q_all,axis=1))
        res['pair_gate_all_open_max_numerical_error']=eps
        res['pair_gate_all_open_order_identical']=True
        for typ,cases,key in [('E4',e,'pair_margins'),('E9',learned,'margins')]:
            pairs=np.array(cases['pairs'])
            Mij=np.asarray(cases[key])
            H=np.zeros((len(P),10,10))
            H[:,pairs[:,0],pairs[:,1]]=Mij
            H-=H.transpose(0,2,1).copy()
            q=H.sum(2)/10.
            R=H-(q[:,:,None]-q[:,None,:])
            assert np.max(np.abs(R.sum(2)))<1e-10
            res[typ+'_residual_energy_ratio_pct']=100*np.sum(R*R)/np.sum(H*H)
        idx=(mx!=md)
        illustrative_path='Andorra/canvas_1629768327.jpg'
        j=paths.index(illustrative_path)
        assert j<64
        assert sha(root/'compressed_dataset'/illustrative_path)==next(x['sha256'] for x in rows(sp/'manifest.csv') if x['relative_path']==illustrative_path)
        res['andorra']={'path':paths[j],'a':labels[P[j,a[j]]],'b':labels[P[j,b[j]]],'primary':A[j],'rival':B[j],'drop':drops[j],'weight':lam,'full_gap':s0[j,a[j]]-s0[j,b[j]]}

        if idx.any():
            j=np.argmax(drops[ii,md]-drops[ii,mx])
            res['example']={'path':paths[j],'a':labels[P[j,a[j]]],'b':labels[P[j,b[j]]],'primary':A[j],'rival':B[j],'drop':drops[j],'weight':lam}
        outp.append(res)
    return outp

def geo():
    manifest=rows(sp/'manifest.csv')
    meta=[x for x in manifest if x['split']=='test']
    paths,y,groups=index_data(meta,'group_id')
    assert len(meta)==7504
    data={}
    old=rd(rep/'paired_inputs_index.json')
    data['gl5']=collect(paths,y,lambda s:rep/'paired_inputs'/old['full_train/'+str(s)]['predictions'])
    for s in seeds:
        r=old['full_train/'+str(s)]
        assert sha(rep/'paired_inputs'/r['predictions'])==r['predictions_sha256']
    frames=[np.load(adv/f'seed_{s}/handoff/test/scores.npz',allow_pickle=False) for s in seeds]
    order=np.array([z['order'] for z in frames],dtype=int)
    scores=np.array([z['scores'] for z in frames])
    data['g']=order[:,:,:5]
    assert np.array_equal(np.sort(data['gl5'],2),np.sort(data['g'],2))
    for k in [5,10]:
        pool=order[:,:,:k]
        sorted_idx=np.argsort(-np.take_along_axis(scores,pool,axis=2),axis=2,kind='stable')[:,:,:5]
        data['gld'+str(k)]=np.take_along_axis(pool,sorted_idx,axis=2)
    assert np.isclose(metrics(y,data['g'])['macro'],64.32709)
    assert np.isclose(metrics(y,data['gld10'])['macro'],65.727508)
    addpair('G_to_GL5',data,'g','gl5',y,groups,True)
    addpair('GL5_to_GLD5',data,'gl5','gld5',y,groups,True)
    addpair('GLD5_to_GLD10',data,'gld5','gld10',y,groups)
    addpair('G_to_GLD10',data,'g','gld10',y,groups)
    results['geo_two_only_GL']=two_only(y,data['g'],data['gl5'],groups)
    pool=order[:,:,:2]
    c=data['g'].copy()
    c[:,:,:2]=np.take_along_axis(pool,np.argsort(-np.take_along_axis(scores,pool,2),axis=2,kind='stable'),2)
    results['geo_two_only_GLD']={'score':metrics(y,c),'vs_global':paired(y,data['g'],c,groups=groups),'vs_frozen':paired(y,data['gld10'],c,groups=groups)}
    results['geo_by_initial_rank']=opportunity_stats(y,data['g'],data['gl5'])
    results['contrast_identity_first64_only']=pair_mechanics(paths,order,scores)
    results['geo_geometry']=dims(meta)
    n=cts(np.array([ids[r['label']] for r in manifest if r['split']=='train']))
    results['geo_train_cohorts']=cohorts(n,y)
    results['geo_pairs']={}
    for pair in [('Vietnam','Thailand'),('Thailand','Indonesia')]:
        rows2=np.isin(y,[ids[t] for t in pair])
        co=np.logical_and(*[(order[:,:,:10]==ids[t]).any(2) for t in pair])
        results['geo_pairs'][' / '.join(pair)]={c:{'support':sum(y==ids[c]),'joint_top10':co[:,y==ids[c]].sum(1)} for c in pair}
    gate_study('geoguessr',paths,y,groups,data['gld10'])
def cohorts(n,y):
    return {k:[int(keep.sum()),int(cts(y)[keep].sum())] for k,l,h in [('1-19',1,19),('20-99',20,99),('100-499',100,499),('500+',500,100000)] for keep in [(n>=l)&(n<=h)&(cts(y)>0)]}
def osv():
    meta=rows(osvd/'dimensions_sequence.csv')
    paths,y,groups=index_data(meta,'sequence')
    assert len(meta)==10000
    n=np.array([int(x['osv_train']) for x in rows(osvd/'country_counts.csv')])
    results['osv_train_cohorts']=cohorts(n,y)
    results['osv_geometry']=dims(meta)
    results['sequences']=len(set(groups))
    data={}
    for v in ['global','rerank']:
        data['nat'+v]=collect(paths,y,lambda s:nat/f'seed_{s}/test/{v}/predictions.csv')
        data['ext'+v]=collect(paths,y,lambda s:ext/f'seed_{s}/external_{v}/osv10k.csv')
    for mode in ['nat','ext']:
        assert np.array_equal(np.sort(data[mode+'global'],2),np.sort(data[mode+'rerank'],2))
        addpair('OSV_'+mode,data,mode+'global',mode+'rerank',y,groups,True)
    assert np.isclose(results['OSV_nat']['after']['macro'],64.16598)
    for mode in ['nat','ext']:
        results['osv_two_only_'+mode]=two_only(y,data[mode+'global'],data[mode+'rerank'],groups)
    results['matched_osv']=comparison(y,data)
    results['by_geometry']={}
    w=np.array([int(x['width']) for x in meta]);h=np.array([int(x['height']) for x in meta])
    masks=[(w==z)&(h==512) for z in [682,910]]
    for name,mask in zip(['682x512','910x512','other'],masks+[~(masks[0]|masks[1])]):
        results['by_geometry'][name]={'n':mask.sum()}
        for mode in ['nat','ext']:
            x,z=(data[mode+v][:,mask,:] for v in ['global','rerank'])
            t=y[mask]
            q=paired(t,x,z,groups=np.asarray(groups)[mask])
            results['by_geometry'][name][mode]={**{k:q[k] for k in ('net_pp','fixed','harmed','ci_top1_pp')},'initial_pct':metrics(t,x)['top1'],'final_pct':metrics(t,z)['top1'],'gap_pct':metrics(t,x)['top5']-metrics(t,x)['top1']}
    shared=np.where((cts(y[masks[0]])>=10)&(cts(y[masks[1]])>=10))[0]
    results['by_geometry']['shared_labels_atleast10']=len(shared)
    for mode in ['nat','ext']:
        net=(data[mode+'rerank'][:,:,0]==y).astype(float)-(data[mode+'global'][:,:,0]==y)
        vals=np.array([[net[:,mm&(y==i)].mean()*100 for i in shared] for mm in masks])
        results['by_geometry'][mode+'_equal_classes']={'means':vals.mean(1),'greater_682':(vals[0]>vals[1]+1e-8).sum(),'greater_910':(vals[0]+1e-8<vals[1]).sum()}
    gate_study('osv',paths,y,groups,None)
geo()
osv()
results['hash_prediction_files']=hashes
(out/'kiem_chung.json').write_text(json.dumps(results,default=scalar,ensure_ascii=False,indent=2),encoding='utf-8')
with (out/'phan_ra_theo_lop.csv').open('w',newline='',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['comparison','label','test_support','delta_f1_pp','contribution_macro_pp','fixed_across_3_seeds','harmed_across_3_seeds']);w.writerows(classrows)
print('Verified',len(hashes),'prediction files. Tables:',list(results))

