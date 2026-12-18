"""Kiểm tra CSV của job 405558 trên máy, gồm cả ba giao thức và hai split. Python + NumPy."""
from kiem_tra_osv import *
import itertools,collections
done=rd(cr/'complete.json')
assert done['protocol']==rd(cr/'protocol.json') and done['protocol']['seeds']==seeds
assert done['protocol']['manifest_sha256']==sha(sp/'manifest.csv')
assert done['protocol']['frozen_coefficients'] and not done['protocol']['validation_or_test_tuning']
names=('top_left','top_right','bottom_left','bottom_right')
countries={'Vietnam','Thailand'}
def transitions(b,a):
    return dict(n=len(b),before=100*b.mean(),after=100*a.mean(),fix=(a&~b).sum(),harm=(~a&b).sum(),diff=100*(a.mean()-b.mean()))
def get(allr,k,kind=float):return np.array([kind(r[k]) for r in allr])
def aggregate(records,v,split):
    batches=[rr for rr in records if rr[0]['view']==v]
    vs=done['results'][split][v]
    first=[b[0] for b in batches]
    paths=get(first,'relative_path',str)
    t,pre,post,rival=[get(first,k,str) for k in ('true_country','E1','E2','E2_runner_up')]
    count=len(t)//3
    assert all(np.array_equal(paths[:count],paths[i*count:(i+1)*count]) for i in (1,2))
    assert set(t)==countries
    yes=(t==post);ok=(t==pre)
    df=transitions(ok,yes)
    change=np.where(yes,1.,0.)-ok
    df.update(coverage=sum(r['true_in_pool']=='True' for r in first),
        both_in_pool=sum(countries.issubset(r['candidate_labels'].split('|')) for r in first),
        top2_is_pair=sum({a,b}==countries for a,b in zip(post,rival)),
        fixes_unique=len(set(paths[yes&~ok])),harms_unique=len(set(paths[~yes&ok])),
        net_ci=vs['seed_means_of_paired_contrasts']['E2_minus_E1_correct']['image_cluster_bootstrap'],
        true_margin_change=np.mean(get(first,'true_margin_E2')-get(first,'true_margin_E1')))
    df['by_country']={c:transitions(ok[t==c],yes[t==c]) for c in countries}
    df['per_seed']=[]
    df['vn_predictions']=[dict(path=r['relative_path'],seed=r['seed'],before=r['E1'],after=r['E2'],rival=r['E2_runner_up']) for r in first if r['true_country']=='Vietnam']
    df['changes']=[f"{r['seed']} {r['relative_path']} {r['E1']} > {r['E2']}" for r,flip in zip(first,ok!=yes) if flip]
    df['runner_up_counts']=dict(Counter(np.where(yes,rival,post)).most_common(8))
    for s in seeds:
        ix=(get(first,'seed',int)==s)
        chk=vs['per_seed'][str(s)]['E1_to_E2']['all']
        tr=transitions(ok[ix],yes[ix])
        assert (tr['fix'],tr['harm'])==(chk['wrong_to_correct'],chk['correct_to_wrong'])
        df['per_seed'].append(tr)
    if split=='test':
        for s in seeds:
            disk=rows(p2/f'geoguessr/seed_{s}/E0_baseline/test/predictions.csv')
            by={r['relative_path']:r for r in disk}
            start=np.load(adv/f'seed_{s}/handoff/test/scores.npz')['order']
            full=[r for r in rows(sp/'manifest.csv') if r['split']=='test']
            glo={r['relative_path']:labels[k[0]] for r,k in zip(full,start)}
            for r in first:
                if int(r['seed'])!=s:continue
                if v=='top10_with_dense':assert by[r['relative_path']]['predicted_label']==r['E2']
                if v=='top10':assert glo[r['relative_path']]==r['E1']
    for k in (1,2):
        opts=[list(c) for c in itertools.combinations(names,k)]
        rr=[[r for r in b if int(r['n_removed'])==k] for b in batches]
        assert all([r['removed'].split('+') for r in b]==opts for b in rr)
        flat=[r for b in rr for r in b]
        val=lambda key,fn=float:get(flat,key,fn).reshape(len(rr),-1)
        h=val('selected_high',str)=='True';l=val('selected_low',str)=='True'
        assert (h.sum(1)==1).all() and (l.sum(1)==1).all()
        pred=val('prediction_after_removal',str)
        after=pred==t[:,None]
        d=val('true_margin_after_removal')-val('true_margin_E2')
        win=val('winner_margin_after_removal')-val('winner_margin_E2')
        w=np.stack([sum(get(first,'winner_pooling_mass_'+r) for r in subset) for subset in opts],axis=1)
        b=np.stack([sum(get(first,'rival_pooling_mass_'+r) for r in subset) for subset in opts],axis=1)
        assert np.allclose(w[h],w.max(1)) and np.allclose(w[l],w.min(1))
        lam=np.array([vs['per_seed'][r['seed']]['lambda'] for r in first])[:,None]
        err=np.max(np.abs(win-lam*(np.log1p(-w)-np.log1p(-b))))
        assert err<1e-5, err
        res={'max_error_LME':err,'highest_weight_favors_runner':(win[h]>1e-8).sum(),
             'highest_not_max_winner_effect':((win[h]-win.min(1))>1e-8).sum(),
             'true_both_signs':((d.min(1)<-1e-8)&(d.max(1)>1e-8)).sum(),
             'winner_pair_both_signs':((win.min(1)<-1e-8)&(win.max(1)>1e-8)).sum(),
             'some_removal_fixes':(~yes&after.any(1)).sum(),'some_removal_harms':(yes&(~after).any(1)).sum()}
        if k==1:
            assert sum(vv['images_with_helpful_and_noisy_crops'] for vv in vs['per_seed'].values())==res['true_both_signs']
            res['positions']={name:transitions(yes,after[:,i]) for i,name in enumerate(names)}
        for choice,m in [('high',h),('low',l),('all',None)]:
            select=lambda a:a[m] if m is not None else a.mean(1)
            margin=select(d)
            res[choice]={'delta_acc':100*(select(after)*1.-yes).mean(),'true_margin':margin.mean(),
                'true_margin_on_correct':margin[yes].mean(),'true_margin_on_wrong':margin[~yes].mean(),
                'winner_margin':select(win).mean(),'fix':select(after)[~yes].sum(),'harm':(1-select(after)[yes]).sum(),
                'true_margin_increased':(margin>1e-8).sum()}
        for short,label in [('low','low_pooling_weight'),('all','uniform_all_subsets')]:
            e=vs['seed_means_of_paired_contrasts'][f'drop{k}_high_minus_{label}_true_margin']
            assert np.isclose(e['all']['mean'],res['high']['true_margin']-res[short]['true_margin'])
            res['high_vs_'+short+'_ci']=e['image_cluster_bootstrap']
        df['drop_'+str(k)]=res
    return df
def run():
    output={};rowcounts={};summary=[]
    for split in ['val','test']:
        grouped=[]
        expected=[r['relative_path'] for r in rows(sp/'manifest.csv') if r['split']==split and r['label'] in countries]
        for s in seeds:
            f=cr/f'{split}_seed_{s}_crop_ablation.csv'
            hashes[f.name]=sha(f)
            rs=rows(f);rowcounts[f.name]=len(rs)
            assert len(rs)==30*len(expected)
            g=collections.defaultdict(list)
            for r in rs:
                assert int(r['seed'])==s and r['split']==split and r['true_in_pool']=='True'
                g[r['view'],r['relative_path']].append(r)
            assert len(g)==3*len(expected)
            for v in done['results'][split]:
                assert [path for view,path in g if v==view]==expected
            grouped.extend(g.values())
        output[split]={}
        for v in done['results'][split]:
            a=output[split][v]=aggregate(grouped,v,split)
            for k in [1,2]:
                d=a['drop_'+str(k)]
                for t in ['high','low','all']:
                    summary.append(dict(split=split,view=v,drop=k,choice=t,examples=a['n'],**d[t]))
    write_rows('crop_tong_hop.csv',summary)
    output['rowcounts']=rowcounts;output['hashes']=hashes
    (out/'crop.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,default=scalar),encoding='utf-8')
    print('Verified',rowcounts)
if __name__=='__main__':run()

