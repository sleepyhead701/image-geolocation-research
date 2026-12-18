from pathlib import Path
import csv
import hashlib
import json
import re
from statistics import mean, stdev

ROOT=Path('F:/geoguessr')
WORK=ROOT/'tmp/results_all_20261117'
payload=json.loads((WORK/'remote_sources.json').read_text(encoding='utf8'))
NEW='ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68'
OLD='9cbd8b70e8522b5aa4a20fba4fa7b2ecea855cf377f98e41ebb162a07f8a8040'
FIELDS=['top1_accuracy','top5_accuracy','macro_f1_supported','rare','mid']
TITLES=['Top-1','Top-5','Macro-F1','Macro-F1 nhóm 1–19','Macro-F1 nhóm 20–99']
JOB={'fusion_v1':'10312','gated_v2_20261105_221210':'10429',
     'foundation_v3_20261106_112149':'10680','prototype_xai_20261108_193328':'11924',
     'qwen_matched_20261108_195900':'11926','streetclip_followup_20261110_183539':'12398',
     'streetclip_geometry_20261110_185627':'12401','streetclip_rerank_20261110_191445':'12409',
     'streetclip_rerank_rectangular_20261111_175051':'12718',
     'streetclip_lora_rerank_20261113_185850':'23357','streetclip_linear_la_20261113_231849':'26051'}
HEAD={'linear_ce':'linear CE','cosine_ce':'cosine CE','cosine_weighted':'cosine weighted CE',
      'cosine_la_tau025':'cosine LA τ=0,25','cosine_la_tau05':'cosine LA τ=0,5',
      'cosine_la_tau075':'cosine LA τ=0,75','cosine_la_tau1':'cosine LA τ=1',
      'linear_natural':'linear CE tự nhiên','linear_crt':'linear cRT cân bằng lớp',
      'linear_la_tau025':'linear LA τ=0,25','linear_la_tau05':'linear LA τ=0,5',
      'linear_la_tau075':'linear LA τ=0,75','linear_la_tau1':'linear LA τ=1'}
ENC={'streetclip':'StreetCLIP','siglip2':'SigLIP 2-B/16','dinov2':'DINOv2-B/14'}
sizes={'reference_la':'336 × 336','E1_linear':'336 × 336','E3_global_crt':'336 × 336',
       'E1_HR_linear':'504 × 504','E2_linear':'global 336 và 4 crop 336',
       'E3_local_crt':'global 336 và 4 crop 336','rectangular_la':'504 × 224',
       'square_hr_la':'504 × 504','global_local_la':'global 336 và 4 crop 336'}
names={'reference_la':'cosine LA τ=0,5','E1_linear':'E1 linear CE',
       'E3_global_crt':'E3 global linear cRT','E1_HR_linear':'E1-HR linear CE',
       'E2_linear':'E2 global + crop linear CE','E3_local_crt':'E3 global + crop linear cRT',
       'rectangular_la':'cosine LA τ=0,5','square_hr_la':'cosine LA τ=0,5',
       'global_local_la':'cosine LA τ=0,5'}


def metadata(path,metric):
    parts=path.split('/')
    suite=parts[1]
    group_parts=[p for p in parts[2:] if not re.fullmatch(r'seed_\d+',p)]
    if group_parts[-2:]==['test','metrics.json']:group_parts=group_parts[:-2]
    elif group_parts[-1:] == ['metrics.json']:group_parts=group_parts[:-1]
    group=suite+'/'+('/'.join(group_parts) or 'model')
    seed_match=re.search(r'/seed_(\d+)/',path)
    seed=int(seed_match.group(1)) if seed_match else metric.get('seed')
    job=JOB.get(suite,'')
    variant=group_parts[-1] if group_parts else ''
    encoder='StreetCLIP';size='';classifier='';stage=suite;note='';family=None
    if suite.startswith('foundation_v3'):
        encoder=ENC[group_parts[0]];classifier=HEAD[group_parts[1]]
        size='NaFlex 512 patch' if group_parts[0]=='siglip2' else '336 × 336'
        label=f'{encoder} {size} + {classifier}'
    elif suite.startswith('prototype_xai'):
        encoder=ENC[group_parts[0]]
        size='NaFlex 512 patch' if group_parts[0]=='siglip2' else '336 × 336'
        classifier={'classifier_only':'cosine LA τ=0,5 (đối chứng)',
                    'prototype_only':'prototype toàn ảnh',
                    'fusion':f"classifier + prototype α={metric.get('prototype_weight','?')}"}[variant]
        label=f'{encoder} + {classifier}'
        if variant=='prototype_only':note='Prototype xác định từ train, đánh giá một lần.'
        elif variant=='classifier_only':note='Tái hiện classifier job 10680, không huấn luyện encoder mới.'
    elif suite.startswith('gated_v2'):
        encoder='EfficientNet-B0';size='512 × 256'
        classifier={'sign_gate':'gate biển báo','road_gate':'gate vạch đường',
                    'both_fixed':'biển và vạch, gate cố định','both_gate':'biển và vạch, gate thích nghi',
                    'baseline_reference':'baseline frozen'}[variant]
        label=f'EfficientNet-B0 + {classifier}'
    elif suite=='fusion_v1':
        encoder='EfficientNet-B0';size='512 × 256';classifier='Fusion MLP biển và vạch'
        label='EfficientNet-B0 + YOLO11n + vạch đường + Fusion MLP'
    elif suite.startswith('qwen_matched'):
        encoder='Qwen3-VL-4B-Instruct';size='512 × 256';classifier='zero-shot 124 nhãn'
        label=f'{encoder} zero-shot, che giao diện'
        note='Zero-shot, mức giám sát và processor khác classifier học trên train.'
    elif suite.startswith('streetclip_extensions'):
        stage=group_parts[0]
        job={'classifier504':'13164','resolution672':'13165','adapt504':'13166','adapt_selected':'13167'}[stage]
        size='504 × 224' if stage in ('classifier504','adapt504') else '672 × 294'
        if stage in ('classifier504','resolution672'):
            classifier=HEAD[variant];label=f'StreetCLIP {size} + {classifier} (refit 100 epoch)'
        else:
            classifier={'baseline':'cosine LA τ=0,5, trước adaptation',
                        'head_only':'cosine LA τ=0,5, train tiếp head',
                        'lora':'cosine LA τ=0,5 + LoRA Q/V 2 block cuối'}[variant]
            label=f'StreetCLIP {size} + {classifier}'
            if variant=='baseline':note='Đối chứng tái dùng checkpoint trước adaptation.'
    elif suite.startswith('streetclip_linear_la'):
        family=group_parts[0];stage=family;size='672 × 294';classifier=HEAD[variant]
        encoder='StreetCLIP + LoRA' if family=='lora672' else 'StreetCLIP frozen'
        label=f'{encoder} {size} + {classifier} (100 epoch)'
        note='Classifier Linear mới trên cache; encoder cố định. Tau chọn bằng validation.'
    elif suite.startswith('streetclip_lora_rerank'):
        size='672 × 294';encoder='StreetCLIP + LoRA'
        classifier={'lora_global':'cosine LA τ=0,5 (global đối chứng)',
                    'lora_classwise_rerank':'cosine LA τ=0,5 + rerank Top-5 theo ứng viên'}[variant]
        label=f'{encoder} {size} + {classifier}'
        if variant=='lora_global':note='Tái hiện checkpoint LoRA 672; không train lại encoder.'
    elif suite.startswith('streetclip_rerank'):
        size='504 × 224' if 'rectangular' in suite else '336 × 336'
        classifier={'global':'cosine LA τ=0,5, global',
                    'mean':'rerank Top-5 bằng trung bình 4 crop',
                    'classwise':'rerank Top-5 bằng điểm crop theo ứng viên'}[variant]
        label=f'StreetCLIP {size} + {classifier}'
        if variant=='global':note='Đối chứng tái dùng global đã huấn luyện trước đó.'
    elif suite.startswith('streetclip_geometry') or suite.startswith('streetclip_followup'):
        size=sizes[variant];classifier=names[variant]
        label=f'StreetCLIP {size} + {classifier}'
    else:
        raise ValueError(f'Unmapped full-test experiment: {path}')
    return {'group_key':group,'model':label,'encoder':encoder,'size':size,
            'classifier':classifier,'stage':stage,'job':job,'seed':seed,'note':note,'family':family}


individual=[];excluded=[]
for source in payload['records']:
    if source['kind']!='metrics':continue
    m=source['content'];path=source['path']
    if m.get('smoke_run') or m.get('partial_evaluation') or m.get('samples') not in (7502,7504):
        excluded.append(path);continue
    if m.get('num_output_labels')!=124 or m.get('evaluated_labels')!=111:
        raise ValueError(f'Unexpected label coverage: {path}')
    if m.get('split') not in (None,'test'):
        excluded.append(path);continue
    manifest=m.get('manifest_sha256')
    split='Mới 7504' if m['samples']==7504 else 'Cũ 7502'
    if manifest and manifest!=(NEW if m['samples']==7504 else OLD):
        raise ValueError(f'Unexpected manifest: {path}')
    record=metadata(path,m)
    record.update(split=split,samples=m['samples'],manifest=manifest or (NEW if m['samples']==7504 else OLD),
                  source=path,source_sha256=source['sha256'],epoch=m.get('checkpoint_epoch'),
                  checkpoint=m.get('checkpoint_sha256',''))
    for field in FIELDS[:3]:record[field]=m[field]
    record['rare']=m.get('cohorts_by_unique_image_count',{}).get('1-19',{}).get('macro_f1_supported')
    record['mid']=m.get('cohorts_by_unique_image_count',{}).get('20-99',{}).get('macro_f1_supported')
    record['rare_samples']=m.get('cohorts_by_unique_image_count',{}).get('1-19',{}).get('samples')
    record['mid_samples']=m.get('cohorts_by_unique_image_count',{}).get('20-99',{}).get('samples')
    individual.append(record)

# Keep the historically reported Kaggle run separate from the later verified checkpoint.
legacy=ROOT/'output/results/job_10312/baseline_reference_metrics.json'
m=json.loads(legacy.read_text())
individual.append({'group_key':'legacy_kaggle_reference','model':'EfficientNet-B0 tham chiếu log Kaggle cũ',
 'encoder':'EfficientNet-B0','size':'512 × 256','classifier':'ImageNet fine-tune',
 'stage':'Kaggle tham chiếu lịch sử','job':'Kaggle','seed':None,'epoch':None,'checkpoint':'',
 'note':'Tham chiếu 62,70% từ log Kaggle trước đó; tách khỏi checkpoint best.pt được xác minh sau này.',
 'split':'Cũ 7502','samples':7502,'manifest':OLD,
 'source':'output/results/job_10312/baseline_reference_metrics.json',
 'source_sha256':hashlib.sha256(legacy.read_bytes()).hexdigest(),
 **{k:m[k] for k in FIELDS[:3]},
 'rare':m['cohorts_by_unique_image_count']['1-19']['macro_f1_supported'],
 'mid':m['cohorts_by_unique_image_count']['20-99']['macro_f1_supported'],
 'rare_samples':36,'mid_samples':267})

groups={}
for row in individual:groups.setdefault(row['group_key'],[]).append(row)
aggregates=[]
for key,rr in groups.items():
    if len({r['seed'] for r in rr})!=len(rr):raise ValueError(f'Duplicate seed in {key}')
    if len(rr) not in (1,3):raise ValueError(f'Incomplete experiment group {key}: {len(rr)}')
    sample_counts={r['samples'] for r in rr}
    assert len(sample_counts)==1
    summary={k:rr[0].get(k) for k in ['group_key','model','encoder','size','classifier','stage','job','note','split','samples','manifest','family']}
    summary['runs']=len(rr)
    summary['seeds']=', '.join(str(r['seed']) for r in sorted(rr,key=lambda x:x['seed'] or 0) if r['seed'] is not None)
    summary['source']='; '.join(r['source'] for r in rr)
    summary['source_sha256']='; '.join(r['source_sha256'] for r in rr)
    for field in FIELDS:
        values=[r[field] for r in rr]
        summary[field]=mean(values) if all(v is not None for v in values) else None
        summary[field+'_std']=stdev(values) if len(values)>1 and all(v is not None for v in values) else None
    aggregates.append(summary)

# Exact independent cross-check against every directly measured field in summary CSVs.
checks=0
for source in payload['records']:
    if source['kind']!='csv' or not source['path'].endswith('test_mean_std.csv'):continue
    path=source['path'];suite=path.split('/')[1]
    candidates=[g for g in aggregates if g['group_key'].startswith(suite+'/')]
    if '/streetclip_extensions_' in '/'+path:
        stage=path.split('/')[2];candidates=[g for g in candidates if g['stage']==stage]
    for original in source['content']:
        for g in candidates:
            variant=original.get('variant',original.get('method',original.get('head')))
            if not g['group_key'].endswith('/'+str(variant)):continue
            if original.get('family') and g.get('family')!=original['family']:continue
            if original.get('encoder') and g['encoder']!=ENC[original['encoder']]:continue
            for field,stored in [('top1_accuracy','top1_accuracy_mean'),('top5_accuracy','top5_accuracy_mean'),
                                 ('macro_f1_supported','macro_f1_supported_mean'),
                                 ('rare','macro_f1_1-19_mean'),('mid','macro_f1_20-99_mean')]:
                if original.get(stored) not in (None,''):
                    assert abs(g[field]-float(original[stored]))<1e-12,(path,g['group_key'],field)
                    checks+=1

aggregates.sort(key=lambda r:(r['split']!='Mới 7504',-r['macro_f1_supported'],r['group_key']))
for i,r in enumerate(aggregates,1):r['id']=f'C{i:03d}'
ids={r['group_key']:r['id'] for r in aggregates}
individual.sort(key=lambda r:(r['split']!='Mới 7504',ids[r['group_key']],r['seed'] or 0))
for i,r in enumerate(individual,1):r['id']=f'R{i:03d}';r['configuration_id']=ids[r['group_key']]
best={}
for split in ('Mới 7504','Cũ 7502'):
    candidates=[r for r in aggregates if r['split']==split and r['runs']==3]
    best[split]=[{**max(candidates,key=lambda r:r[field]),'metric':title,'field':field}
                 for field,title in zip(FIELDS,TITLES)]
seed_best=[]
for field,title in zip(FIELDS,TITLES):
    candidates=[r for r in individual if r['split']=='Mới 7504' and r['seed'] in (406,407,408)]
    seed_best.append({**max(candidates,key=lambda r:r[field]),'metric':title,'field':field})

result={'date':'2026-11-17','aggregates':aggregates,'individual':individual,'best':best,'seed_best':seed_best,
        'cross_checks':checks,'excluded_metrics':excluded,'remote_run_directories':payload['run_directories'],
        'protocols':{'Mới 7504':{'manifest':NEW,'samples':7504,'rare_samples':36,'mid_samples':269},
                     'Cũ 7502':{'manifest':OLD,'samples':7502,'rare_samples':36,'mid_samples':267}}}
(WORK/'normalized.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'configurations':len(aggregates),'individual_records':len(individual),'cross_checks':checks,
                  'new_winners':[{'metric':r['metric'],'model':r['model'],'value':r[r['field']],'std':r[r['field']+'_std'],'job':r['job']} for r in best['Mới 7504']],
                  'old_winners':[{'metric':r['metric'],'model':r['model'],'value':r[r['field']]} for r in best['Cũ 7502']],
                  'families':sorted({r['job'] for r in aggregates})},ensure_ascii=False,indent=2))
