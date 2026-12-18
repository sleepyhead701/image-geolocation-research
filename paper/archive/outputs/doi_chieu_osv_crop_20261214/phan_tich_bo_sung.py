"""Phân tích mô tả bổ sung, dùng dự đoán đã có. Không hiệu chỉnh tham số trên test."""
from kiem_tra_osv import *
meta=rows(osvd/'dimensions_sequence.csv')
paths,y,groups=index_data(meta,'sequence')
g=collect(paths,y,lambda s:nat/f'seed_{s}/test/global/predictions.csv')
p={a.split('_')[0]:collect(paths,y,lambda s:osv/f'seed_{s}'/a/'test/predictions.csv') for a in ('E0_baseline','E8_candidate_embedding','E9_full','E10_selective')}
b=p['E0'];e=p['E8'];nine=p['E9'];ten=p['E10']
h=~(b[:,:,0]==nine[:,:,0]);h10=~(b[:,:,0]==ten[:,:,0])
assert (h10<=h).all() and (ten[:,:,0][h10]==nine[:,:,0][h10]).all()
z={'global':metrics(y,g),'E0_changes_E9':h.sum(),'E0_changes_E10':h10.sum(),
    'E10_switches_among_E9_changes':100*h10.sum()/h.sum(),'per_seed_switches_E9':h.sum(1),'per_seed_switches_E10':h10.sum(1)}
for a in ['E0','E8']:
 v=p[a];r=np.where((g==y[None,:,None]).any(2),(g==y[None,:,None]).argmax(2)+1,6)
 hit=(v[:,:,0]==y)
 z[a+'_true_rank_from_G']={str(i):[(r==i).sum(),((r==i)&hit).sum()] for i in range(1,7)}
 z[a+'_true_top1_from_rank_6_to_10']=((r==6)&hit).sum()
 z[a+'_over_global']=paired(y,g,v)
z['by_size']={}
for w in [682,910,0]:
 m=np.array([int(row['width'])==w and int(row['height'])==512 if w else not (int(row['height'])==512 and int(row['width']) in [682,910]) for row in meta])
 z['by_size'][w]={'n':m.sum(),'E0_over_G':paired(y[m],g[:,m],b[:,m])['net_pp'],'E8_over_E0':paired(y[m],b[:,m],e[:,m],groups=np.array(groups)[m])}
names=['Thailand/canvas_1629483366.jpg','Thailand/canvas_1630075355.jpg']
manifest={r['relative_path']:r for r in rows(sp/'manifest.csv') if r['split']=='test'}
for name in names:assert sha(root/'compressed_dataset'/name)==manifest[name]['sha256']
z['example']=[]
for s in seeds:
 for r in rows(cr/f'test_seed_{s}_crop_ablation.csv'):
    if r['view']=='top10' and r['n_removed']=='1' and r['selected_high']=='True' and r['relative_path'] in names:
        z['example'].append(r)
of=rows(osvd/'country_counts.csv')
z['rare']=[]
per=rows(out/'osv_theo_lop.csv')
for r in of:
 if 0<int(r['osv_train'])<20 and int(r['osv_test'])>0:
    a=next(v for v in per if v['comparison']=='E8_vs_E0' and v['label']==r['label'])
    z['rare'].append(dict(r,delta=float(a['delta_f1_pp'])))
(out/'phan_tich_bo_sung.json').write_text(json.dumps(z,ensure_ascii=False,default=scalar,indent=2),encoding='utf8')
print(z['E10_switches_among_E9_changes'],z['E0_true_rank_from_G'],z['E8_true_rank_from_G'])
for w,t in z['by_size'].items():print(w,t['E0_over_G'],t['E8_over_E0']['net_pp'],t['E8_over_E0']['ci_top1_pp'])

