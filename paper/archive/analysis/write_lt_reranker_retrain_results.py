"""Write a five-metric comparison only after the three-seed independent audit."""
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FIELDS=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
LABELS={'baseline_release_6433':'Baseline hiện tại + rerank',
        'classifier_tau05_global':'LT-Soups classifier τ=0,5 — toàn ảnh',
        'classifier_tau05_fixed_rerank':'LT-Soups classifier τ=0,5 + rerank cũ cố định',
        'ltsoups_tau1_rerank':'LT-Soups classifier τ=1 + rerank cũ',
        'classifier_tau05_retrained_rerank':'LT-Soups classifier τ=0,5 + rerank học lại'}


def main():
    path=max(ROOT.glob('outputs/lt_reranker_retrain_audit_*/verified_status_and_results.json'))
    audit=json.loads(path.read_text(encoding='utf-8'));job=audit['jobs'][0]
    assert job['complete'] and all(s['training_complete'] and s['epochs_run']==60 for s in job['seeds'])
    assert job['retrain_checks']['independently_verified_old_checkpoints_unchanged']==99
    variants={}
    for row in job['reference_summary']:
        variants[row['variant']]={f:{'mean':row[f+'_mean'],'std':row[f+'_std']} for f in FIELDS}
    for name,row in job['audited_results'].items():variants[name]=row['statistics']
    for f in FIELDS:
        for stat in ('mean','std'):
            assert abs(variants['baseline_release_6433'][f][stat]-audit['baseline']['statistics'][f][stat])<1e-12
    candidate='classifier_tau05_retrained_rerank'
    comparisons=[{'variant':candidate,'reference':ref,'delta_percentage_points':{
        f:100*(variants[candidate][f]['mean']-values[f]['mean']) for f in FIELDS}}
        for ref,values in variants.items() if ref!=candidate]
    selections=[{'seed':s['seed'],'epoch':s['local']['epoch'],'lambda':s['local']['weight'],
        'val_macro_f1':s['local']['val_macro_f1'],'val_top1':s['local']['val_top1'],'epochs_run':60}
        for s in job['seeds']]
    result={'job_id':job['job_id'],'checked_at_utc':audit['checked_at_utc'],'seeds':[406,407,408],
        'test_images_per_seed':7504,'aggregation':'mean and sample standard deviation',
        'units':'fractions in variants; percentage points in comparisons','variants':variants,
        'comparisons':comparisons,'validation_selections':selections,'preservation':job['retrain_checks'],
        'classifier_and_backbone_frozen':True,'reranker_epochs':60,
        'lambda_grid':[0,.125,.25,.5,.75,1,1.5],'test_used_for_selection':False}
    target=path.parent/'comparison_five_metrics.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    rows=''.join('<tr><td>'+escape(LABELS[name])+'</td>'+''.join(
        f'<td>{100*values[f]["mean"]:.2f} ± {100*values[f]["std"]:.2f}</td>' for f in FIELDS)+'</tr>'
        for name,values in variants.items())
    delta_rows=''.join('<tr><td>'+escape(LABELS[c['reference']])+'</td>'+''.join(
        f'<td>{c["delta_percentage_points"][f]:+.2f}</td>' for f in FIELDS)+'</tr>' for c in comparisons)
    selected_rows=''.join(f'<tr><td>{s["seed"]}</td><td>{s["epoch"]}</td><td>{s["lambda"]:g}</td>'
        f'<td>{100*s["val_macro_f1"]:.2f}</td><td>{100*s["val_top1"]:.2f}</td></tr>' for s in selections)
    per_seed=''
    for name,values in job['audited_results'].items():
        for row in values['per_seed']:
            per_seed+='<tr><td>'+escape(LABELS[name])+f'</td><td>{row["seed"]}</td>'+''.join(
                f'<td>{100*row["metrics"][f]:.2f}</td>' for f in FIELDS)+'</tr>'
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LT-Soups classifier τ=0,5 — reranker học lại</title><style>
body{font:16px/1.6 "Segoe UI",Arial,sans-serif;max-width:1250px;margin:36px auto;padding:0 24px;color:#203044}
h1{font-size:29px}h2{font-size:22px;margin-top:32px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border:1px solid #d5e0e8;padding:10px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf4f8}
.note{background:#eef6fb;padding:16px;border-left:4px solid #25628b}a{color:#125b92}
</style><h1>LT-Soups classifier τ=0,5 — reranker học lại</h1><p>Job '''+escape(job['job_id'])+''', đủ ba seed 406/407/408. Mỗi seed 7.504 ảnh test, 124 đầu ra; Macro-F1 trên 111 nhãn có ground truth.</p>
<div class="note">Giữ nguyên classifier τ=0,5 của job 254390, merged backbone và cache của job 237631. Chỉ học lại local head cosine từ khởi tạo mới theo seed, 60 epoch, LR0,001, batch512, weight decay0,0001, LAτ0,5, crop pooling classwise log-mean-exp. Dải λ: 0; 0,125; 0,25; 0,5; 0,75; 1; 1,5. Chọn bằng Macro-F1 validation, rồi Top-1, λ nhỏ hơn và epoch sớm hơn.</div>
<h2>Năm chỉ số test</h2><p>Đơn vị %, trung bình ± độ lệch chuẩn mẫu qua ba seed. Số liệu mới được tính lại độc lập từ predictions.csv, khớp metrics.json và bảng tổng hợp của job.</p>
<table><tr><th>Cấu hình</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th><th>F1 1–19</th><th>F1 20–99</th></tr>'''+rows+'''</table>
<h2>Chênh lệch của reranker học lại</h2><p>Đơn vị điểm phần trăm, tính trước khi làm tròn.</p><table><tr><th>So với</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th><th>F1 1–19</th><th>F1 20–99</th></tr>'''+delta_rows+'''</table>
<h2>Checkpoint và λ chọn trên validation</h2><p>Tất cả seed đều học đủ 60 epoch. Chọn xong cả ba seed trước khi chấm test; λ=0 và epoch 0 được giữ làm phương án toàn ảnh.</p>
<table><tr><th>Seed</th><th>Epoch chọn</th><th>λ chọn</th><th>Val Macro-F1 (%)</th><th>Val Top-1 (%)</th></tr>'''+selected_rows+'''</table>
<h2>Kết quả từng seed</h2><table><tr><th>Cấu hình</th><th>Seed</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th><th>F1 1–19</th><th>F1 20–99</th></tr>'''+per_seed+'''</table>
<h2>Kiểm chứng và bảo toàn</h2><p>Đã tái lập đúng Top-1, tập Top-5 và đủ năm chỉ số của classifier toàn ảnh cũ trên cả 7.504 ảnh mỗi seed. Reranker chỉ đổi thứ tự trong Top-5 đó. Đã kiểm tra độc lập cách chọn epoch/λ từ validation_history.csv; toàn bộ hash SHA-256, kích thước và mtime của hai run nguồn giữ nguyên, gồm 99 checkpoint. Baseline phát hành cũng được kiểm tra trước/sau. Không huấn luyện lại classifier hoặc encoder; không thay split.</p>
<p><a href="verified_status_and_results.json">Audit độc lập, trạng thái Slurm và số liệu thô</a> · <a href="comparison_five_metrics.json">Bảng so sánh và λ có cấu trúc</a></p></html>'''
    report=path.parent/'results_report.html';report.write_text(html,encoding='utf-8')
    print(json.dumps({'report':str(report),'comparison':str(target),'selections':selections,
        'variants':{name:{f:{'mean':100*v[f]['mean'],'std':100*v[f]['std']} for f in FIELDS}
                    for name,v in variants.items()},'comparisons':comparisons,'checks':job['retrain_checks']},ensure_ascii=True))


if __name__=='__main__':main()
