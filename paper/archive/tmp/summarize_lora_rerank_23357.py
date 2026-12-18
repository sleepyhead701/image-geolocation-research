from pathlib import Path
import csv
import json
from statistics import mean,stdev

root=Path('F:/geoguessr')
folder=root/'output/analysis/streetclip_lora_rerank_20261113_185850'
read=lambda path:list(csv.DictReader(path.open(encoding='utf8')))
summary=read(folder/'test_mean_std.csv')
comparison=read(folder/'comparison_five_metrics.csv')
paired=read(folder/'paired_changes.csv')
selection=read(folder/'selected_by_validation.csv')
complete=json.loads((folder/'complete.json').read_text())
assert complete['original_checkpoints_unchanged'] and complete['global_replay_passed_all_seeds'] and complete['top5_preserved_all_seeds']
assert complete['plan']['split_counts']=={'train':34997,'val':7495,'test':7504}
labels_by_seed=[]
rare_stats=[]
individual=[]
for seed in (406,407,408):
    reports=[]
    classes=[]
    for variant in ('lora_global','lora_classwise_rerank'):
        metrics=json.loads((folder/f'seed_{seed}/{variant}/test/metrics.json').read_text())
        per_class={r['label']:r for r in read(folder/f'seed_{seed}/{variant}/test/per_class.csv')}
        assert metrics['samples']==7504 and metrics['num_output_labels']==124 and metrics['evaluated_labels']==111
        reports.append(metrics);classes.append(per_class)
        individual.append({'seed':seed,'variant':variant,'top1':metrics['top1_accuracy'],'top5':metrics['top5_accuracy'],
            'macro_f1':metrics['macro_f1_supported'],
            'macro_f1_1-19':metrics['cohorts_by_unique_image_count']['1-19']['macro_f1_supported'],
            'macro_f1_20-99':metrics['cohorts_by_unique_image_count']['20-99']['macro_f1_supported']})
    assert reports[0]['top5_accuracy']==reports[1]['top5_accuracy']
    for replay_name in ('validation_replay.json','test_replay.json'):
        replay=json.loads((folder/f'seed_{seed}/{replay_name}').read_text())
        assert replay['five_metrics_match'] and replay['top1_mismatches']==0 and replay['top5_set_mismatches']==0
    for variant,metrics in zip(('lora_global','lora_classwise_rerank'),reports):
        for group in ('all','1-19','20-99'):
            pair=next(r for r in paired if r['seed']==str(seed) and r['cohort']==group)
            if variant=='lora_classwise_rerank':
                before=reports[0]['top1_accuracy'] if group=='all' else reports[0]['cohorts_by_unique_image_count'][group]['top1_accuracy']
                after=metrics['top1_accuracy'] if group=='all' else metrics['cohorts_by_unique_image_count'][group]['top1_accuracy']
                assert round((after-before)*int(pair['samples']))==int(pair['net_correct'])
    for v,c in enumerate(classes):
        supported=[r for r in c.values() if int(r['unique_images'])<=19 and int(r['eval_support'])>0]
        all_rare=[r for r in c.values() if int(r['unique_images'])<=19]
        tp=sum(round(float(r['recall'])*int(r['eval_support'])) for r in supported)
        predicted=sum(int(r['predicted_count']) for r in all_rare)
        rare_stats.append({'seed':seed,'variant':('lora_global','lora_classwise_rerank')[v],
            'samples':36,'true_positive':tp,'predicted_count':predicted,'false_positive':predicted-tp,
            'top1':reports[v]['cohorts_by_unique_image_count']['1-19']['top1_accuracy'],
            'macro_precision':mean(float(r['precision']) for r in supported),
            'macro_recall':mean(float(r['recall']) for r in supported)})
    labels_by_seed.append(classes)

def export(name,rows):
    with (folder/name).open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

export('five_metrics_per_seed.csv',individual)
export('rare_precision_recall_diagnostic.csv',rare_stats)
changes=[]
for label,record in labels_by_seed[0][0].items():
    if int(record['eval_support'])==0:continue
    before=mean(float(pair[0][label]['f1']) for pair in labels_by_seed)
    after=mean(float(pair[1][label]['f1']) for pair in labels_by_seed)
    n=int(record['unique_images'])
    cohort='1-19' if n<=19 else '20-99' if n<=99 else '100-499' if n<=499 else '500+'
    changes.append({'label':label,'cohort':cohort,'unique_images':n,'test_images':int(record['eval_support']),
                    'lora_f1_mean':before,'rerank_f1_mean':after,'change_percentage_points':100*(after-before)})
export('per_class_changes_three_seeds.csv',sorted(changes,key=lambda r:r['change_percentage_points'],reverse=True))
group_stats={}
for cohort in ('1-19','20-99'):
    selected=[r for r in changes if r['cohort']==cohort]
    group_stats[cohort]={'supported_labels':len(selected),
        'improved':sum(r['change_percentage_points']>1e-10 for r in selected),
        'decreased':sum(r['change_percentage_points']<-1e-10 for r in selected),
        'unchanged':sum(abs(r['change_percentage_points'])<=1e-10 for r in selected)}

# Recompute every mean/std from the downloaded per-seed metrics.
for row in summary:
    group=[r for r in individual if r['variant']==row['variant']]
    for display,key in [('top1','top1_accuracy'),('top5','top5_accuracy'),('macro_f1','macro_f1_supported'),
                        ('macro_f1_1-19','macro_f1_1-19'),('macro_f1_20-99','macro_f1_20-99')]:
        assert abs(mean(r[display] for r in group)-float(row[key+'_mean']))<1e-12
        assert abs(stdev(r[display] for r in group)-float(row[key+'_std']))<1e-12

fmt=lambda v:f'{100*float(v):.2f}'.replace('.',',')
metric_names=['Top-1','Top-5','Macro-F1','Macro-F1 nhóm 1–19','Macro-F1 nhóm 20–99']
text='''# Kết quả job 23357 LoRA 672 kết hợp rerank theo ứng viên

Job phucdt_lora_rerank hoàn tất COMPLETED, exit 0:0, sau 03:07:37.
MIG H200 2g.35gb. Ba seed 406, 407, 408. Cùng split mới 34.997 train,
7.495 validation, 7.504 test; đủ 124 đầu ra và 111 nhãn có ảnh test.

Encoder LoRA và global head giữ nguyên. Ảnh global 672 × 294 và bốn crop E2
336 × 336 dùng cùng encoder adapted theo seed. Chỉ local cosine head được học.
Checkpoint epoch và lambda của rerank được chọn bằng validation Macro-F1.

## Đủ năm chỉ số

Các giá trị là trung bình ba seed. Chênh lệch tính từ số đầy đủ trước làm tròn.

| Chỉ số | LoRA 672 gốc (%) | LoRA và rerank (%) | Thay đổi điểm phần trăm |
|---|---:|---:|---:|
'''
for title,row in zip(metric_names,comparison):
    delta=float(row['change_percentage_points'])
    text+=f"| {title} | {fmt(row['lora_global_mean'])} | {fmt(row['lora_rerank_mean'])} | {delta:+.2f} |\n".replace('.',',')
text+='''
Macro-F1 tăng ở cả ba seed: khoảng +2,37 / +2,41 / +1,89 điểm. Top-1 tăng
ròng 56 / 36 / 43 ảnh đúng. Top-5 giữ nguyên vì tập năm ứng viên cố định theo
global LoRA; rerank chỉ sắp xếp lại và không đưa thêm nhãn mới vào tập đó.

## Các lớp ít ảnh

Nhóm 20–99 có 269 ảnh test thuộc 31 nhãn. Macro-F1 tăng 57,64% lên 61,33%,
tăng 3,68 điểm; 21 nhãn tăng F1, chín nhãn giảm, một nhãn giữ nguyên. Số ảnh
đúng ròng tăng 6 / 5 / 6 qua ba seed. Đây là cải thiện cả F1 và accuracy nhóm.

Nhóm 1–19 chỉ có 36 ảnh test thuộc 24 nhãn. Macro-F1 tăng 37,63% lên 41,21%,
tăng 3,58 điểm. Tuy nhiên, accuracy nhóm giảm từ 58,33% xuống 52,78%: mỗi seed
giảm từ 21 xuống 19 ảnh đúng. Không nên gọi đây là cải thiện đồng thời mọi chỉ số.

Macro-precision trên 24 nhãn hiếm tăng trung bình 34,75% lên 43,17%, còn
macro-recall giảm 47,92% xuống 43,75%. Số ảnh được gán vào 37 lớp hiếm giảm
trung bình từ 43 xuống 29,33; true positive từ 21 xuống 19, false positive từ
22 xuống 10,33. Mô hình ít gán nhầm ảnh của lớp khác vào các lớp hiếm hơn, nhờ
đó F1 có thể tăng dù bỏ lỡ thêm ảnh hiếm thật. Các trung bình không nguyên là
trung bình số đếm của ba seed, không phải số ảnh của một seed.

Trong 24 nhãn hiếm có test: sáu nhãn tăng F1, ba nhãn giảm và 15 nhãn giữ nguyên.
Greenland, Vietnam, Madagascar, China và Guam là các ví dụ tăng; Andorra,
Jersey và Isle of Man giảm. Mỗi nhãn có rất ít ảnh nên cần xem từng mẫu và
kiểm chứng thêm trên ảnh độc lập, không chỉ nhìn trung bình nhóm.

## Lựa chọn theo validation

| Seed | Epoch | Lambda | Macro-F1 validation (%) |
|---|---:|---:|---:|
'''
for r in selection:text+=f"| {r['seed']} | {r['epoch']} | {r['weight']} | {fmt(r['val_macro_f1'])} |\n"
text+='''
## Kiểm chứng và cách dùng kết quả

Đã xác nhận baseline tái hiện đúng dự đoán Top-1, tập Top-5 và đủ năm chỉ số
trên validation/test ở cả ba seed. Checkpoint LoRA gốc không đổi; tập ứng viên
Top-5 của rerank giữ nguyên. Các giá trị trung bình và độ lệch chuẩn đã được
tính lại độc lập từ metric từng seed; số ảnh đúng ròng khớp paired_changes.csv.
37 tệp kết quả được tải về và kiểm tra SHA256.

So với các cấu hình đã tổng hợp trước job này, bản mới có điểm trung bình cao
nhất về Top-1, Macro-F1, F1 nhóm 1–19 và F1 nhóm 20–99. Top-5 97,88% vẫn thấp
hơn cực đại cũ 98,06% của classifier cosine LA tau=0,25 ở 672. Phát biểu này là
mô tả các thí nghiệm đã chạy trên cùng test, không phải kiểm chứng trên test mới.

Nếu ưu tiên Macro-F1 toàn tập, bản kết hợp đang là lựa chọn chính tốt hơn.
Nếu ưu tiên số ảnh hiếm đoán đúng hoặc recall, cần giữ LoRA gốc làm đối chứng
vì rerank hiện làm giảm accuracy của nhóm cực hiếm. Chưa nên chốt một cơ chế
riêng cho lớp hiếm chỉ từ 36 ảnh test. Mọi chỉnh sửa tiếp theo cần chọn bằng
validation và kiểm chứng trên dữ liệu độc lập.

Các tệp chính: comparison_five_metrics.csv, test_mean_std.csv,
five_metrics_per_seed.csv, paired_changes.csv, selected_by_validation.csv,
rare_precision_recall_diagnostic.csv và per_class_changes_three_seeds.csv.
Đây là một thí nghiệm phân loại có thay đổi đầu ra, độc lập với các job XAI.
'''
(folder/'KET_QUA_JOB_23357.md').write_text(text,encoding='utf8')
(folder/'analysis_verification.json').write_text(json.dumps({'group_label_changes':group_stats,
    'mean_std_recomputed':True,'paired_counts_verified':True,'original_checkpoints_unchanged':True,
    'global_replay_passed_all_seeds':True,'top5_preserved_all_seeds':True},indent=2)+'\n')
print(json.dumps({'note':str(folder/'KET_QUA_JOB_23357.md'),'group_changes':group_stats,
                  'five_metrics':comparison},ensure_ascii=False,indent=2))
