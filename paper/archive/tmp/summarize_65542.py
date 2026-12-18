from pathlib import Path
from statistics import mean, stdev
import csv
import json

root = Path('F:/geoguessr/output/analysis/streetclip_linear_la_rerank_20261119_194450')
read = lambda p: list(csv.DictReader(p.open(encoding='utf-8', newline='')))
complete = json.loads((root/'complete.json').read_text())
assert complete['local_head_training_runs'] == 12
assert all(complete[k] for k in ('original_inputs_unchanged', 'global_replay_passed', 'top5_preserved_within_selected_tau'))
table = {r['variant']: r for r in read(root/'test_mean_std.csv')}
new = 'linear_la_classwise_rerank'
old = 'prior_cosine_la_classwise_rerank'
fields = ['top1_accuracy', 'top5_accuracy', 'macro_f1_supported', 'macro_f1_1-19', 'macro_f1_20-99']
per_seed = {variant: [json.loads((root/f'seed_{seed}/{variant}/test/metrics.json').read_text())
                       for seed in (406,407,408)] for variant in table}

def get(metric, field):
    if field.startswith('macro_f1_') and field != 'macro_f1_supported':
        return metric['cohorts_by_unique_image_count'][field.removeprefix('macro_f1_')]['macro_f1_supported']
    return metric[field]

for variant, metrics in per_seed.items():
    assert all(m['samples'] == 7504 and m['num_output_labels'] == 124 and m['evaluated_labels'] == 111 for m in metrics)
    for field in fields:
        values = [get(m, field) for m in metrics]
        assert abs(mean(values)-float(table[variant][field+'_mean'])) < 1e-12
        assert abs(stdev(values)-float(table[variant][field+'_std'])) < 1e-12

diagnostics = read(root/'tail_precision_recall.csv')
cohorts = {}
for group in ('1-19','20-99'):
    cohorts[group] = {variant: {key:mean(float(r[key]) for r in diagnostics if r['variant']==variant and r['cohort']==group)
                               for key in ('macro_precision','macro_recall','top1_accuracy')}
                      for variant in (old,new)}

class_deltas=[]
for seed in (406,407,408):
    before={r['label']:r for r in read(root/f'seed_{seed}/{old}/test/per_class.csv')}
    after={r['label']:r for r in read(root/f'seed_{seed}/{new}/test/per_class.csv')}
    assert set(before)==set(after)
    for label,a in after.items():
        b=before[label]
        assert a['eval_support']==b['eval_support'] and a['unique_images']==b['unique_images']
        if int(a['eval_support'])==0:continue
        class_deltas.append({'seed':seed,'label':label,'unique_images':int(a['unique_images']),
            'test_support':int(a['eval_support']),'old_f1':float(b['f1']),'new_f1':float(a['f1']),
            'delta_pp':100*(float(a['f1'])-float(b['f1']))})
with (root/'verified_per_class_changes.csv').open('w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(class_deltas[0]));w.writeheader();w.writerows(class_deltas)

paired=read(root/'paired_changes.csv')
net={group:[int(r['net_correct']) for r in paired if r['reference']==old and r['cohort']==group]
     for group in ('all','1-19','20-99','100-499','500+')}
selection=json.loads((root/'selected_by_validation.json').read_text())
evidence=json.loads((root/'download_verification.json').read_text())
analysis={'comparison_mean_delta_pp':{field:100*(float(table[new][field+'_mean'])-float(table[old][field+'_mean'])) for field in fields},
    'cohort_diagnostics_mean':cohorts,'net_correct_by_seed_vs_reference':net,
    'global_tau':selection['global_only']['tau'],'rerank_tau':selection['with_rerank']['tau'],
    'seed_mean_std_recalculated':True,'test_images':7504,'output_labels':124,'supported_test_labels':111,
    'slurm_accounting':evidence['accounting'],'xai_status':'PENDING (Priority), no XAI test output'}
(root/'analysis_verification.json').write_text(json.dumps(analysis,indent=2)+'\n',encoding='utf-8')
labels=['Top-1','Top-5','Macro-F1','Macro-F1 nhóm 1–19','Macro-F1 nhóm 20–99']
lines=['# Kết quả job 65542 và trạng thái job 65755','',
'Kiểm tra HPC ngày 19/11/2026: job 65542 COMPLETED (0:0), 00:02:02; job 65755 PENDING do Priority, chưa có output test XAI.',
'','Trung bình ba seed trên cùng 7.504 ảnh test, 124 đầu ra, Macro-F1 trên 111 nhãn có ảnh test. τ=0,25 được chọn bằng validation cho cả global-only và rerank.',
'','| Chỉ số | Đối chứng 23357 | Linear LA + rerank 65542 | Chênh (điểm %) |','|---|---:|---:|---:|']
for field,label in zip(fields,labels):
    a,b=float(table[old][field+'_mean']),float(table[new][field+'_mean'])
    lines.append(f'| {label} | {100*a:.2f}% | {100*b:.2f}% | {100*(b-a):+.2f} |')
lines += ['',
'So với global linear LA cùng τ=0,25: rerank tăng Top-1 0,20 điểm; Macro-F1 1,45 điểm; nhóm 1–19 tăng 3,52 điểm; nhóm 20–99 tăng 1,73 điểm. Top-5 không đổi. Lợi ích này chưa vượt đối chứng cosine LA + rerank về Macro-F1.', '',
'So với bản 64,32%: nhóm 1–19 chỉ 36 ảnh test; số dự đoán đúng giảm từ 19/36 ở mọi seed xuống 16/36, 15/36, 16/36. Nhóm 20–99 mất ròng 18/18/17 dự đoán đúng. Nhóm 500+ tăng ròng 72/85/99 ca đúng, giải thích tại sao Top-1 tổng thể cao hơn dù lớp ít ảnh kém hơn.', '',
'Macro-F1 (mean ± std): bản cũ 64,32 ± 0,38%; bản mới 63,56 ± 0,41%. F1 nhóm 1–19: 41,21 ± 1,60% xuống 36,35 ± 1,92%.', '',
'Nhóm 20–99: precision tăng khoảng 59,57% → 64,30%, recall giảm 65,64% → 59,28%. Nhóm 1–19: recall giảm 43,75% → 34,72%. Đây là đánh đổi precision/recall, không có bằng chứng bản mới cải thiện lớp hiếm so với đối chứng.', '',
'Job 65755 chưa chạy nên chưa thể so XAI với random4, extra_e2 hoặc khẳng định XAI cải thiện bất kỳ chỉ số nào. Không đổi cấu hình đã chọn bằng validation dựa trên điểm test. Không nộp, hủy hoặc sửa job trong lần kiểm tra này.', '',
'Nguồn: complete.json, test_mean_std.csv, selected_by_validation.json, paired_changes.csv, tail_precision_recall.csv và metric/per_class từng seed tải từ output HPC của job 65542. Hash nguồn và trạng thái Slurm lưu ở download_verification.json; các mean/std đã được tính lại từ metric từng seed.']
(root/'KET_QUA_JOB_65542_VA_TRANG_THAI_65755.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
print(json.dumps(analysis,indent=2))
