"""Summarize only independently audited complete three-seed control results."""
from html import escape
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
FIELDS=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
LABELS={'baseline_release_6433':'Baseline hiện tại + rerank',
        'baseline_release_global':'Baseline toàn ảnh',
        'ltsoups_tau1_global':'LT-Soups τ=1 toàn ảnh',
        'ltsoups_tau1_rerank':'LT-Soups τ=1 + rerank cũ',
        'classifier_tau05_global':'LT-Soups: classifier τ=0,5 toàn ảnh',
        'classifier_tau05_fixed_rerank':'LT-Soups: classifier τ=0,5 + rerank cố định'}


def main():
    path=max(ROOT.glob('outputs/lt_classifier_control_audit_*/verified_status_and_results.json'))
    audit=json.loads(path.read_text(encoding='utf-8'))
    job=audit['jobs'][0]
    assert job['complete'] and all(s['training_complete'] and s['epochs_run']==100 for s in job['seeds'])
    assert job['control_checks']['independently_verified_old_checkpoints_unchanged']==90
    variants={}
    for ref in job['reference_summary']:
        variants[ref['variant']]={field:{'mean':ref[field+'_mean'],'std':ref[field+'_std']} for field in FIELDS}
    for variant,result in job['audited_results'].items():
        variants[variant]=result['statistics']
    base=variants['baseline_release_6433']
    comparisons=[]
    for name in ('classifier_tau05_global','classifier_tau05_fixed_rerank'):
        matched='ltsoups_tau1_global' if name.endswith('_global') else 'ltsoups_tau1_rerank'
        references=['baseline_release_6433',matched]
        if name.endswith('_global'):references.append('baseline_release_global')
        for reference in references:
            comparisons.append({'variant':name,'reference':reference,'delta_percentage_points':{
                field:100*(variants[name][field]['mean']-variants[reference][field]['mean']) for field in FIELDS}})
    result={'job_id':job['job_id'],'checked_at_utc':audit['checked_at_utc'],'seeds':[406,407,408],
            'test_images_per_seed':7504,'aggregation':'mean and sample standard deviation',
            'units':'fractions in variants; percentage points in comparisons',
            'variants':variants,'comparisons':comparisons,'preservation':job['control_checks'],
            'classifier_selection':[{'seed':s['seed'],'epoch':s['classifier']['epoch'],
                'val_macro_f1':s['classifier']['val_macro_f1'],'epochs_run':s['epochs_run']} for s in job['seeds']],
            'single_changed_setting':'classifier.tau: 1 -> 0.5; original merged head initialization',
            'fixed_components':'Original backbone, feature caches, local head, rerank lambda, optimizer, EMA and schedule'}
    target=path.parent/'comparison_five_metrics.json'
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    rows=''
    for name,stat in variants.items():
        rows+='<tr><td>'+escape(LABELS[name])+'</td>'+''.join(
            f'<td>{100*stat[field]["mean"]:.2f} ± {100*stat[field]["std"]:.2f}</td>' for field in FIELDS)+'</tr>'
    delta_rows=''.join('<tr><td>'+escape(LABELS[c['variant']])+'</td><td>'+escape(LABELS[c['reference']])+
        '</td>'+''.join(f'<td>{c["delta_percentage_points"][field]:+.2f}</td>' for field in FIELDS)+'</tr>' for c in comparisons)
    selected=''.join(f'<li>Seed {s["seed"]}: học đủ 100 epoch, chọn epoch {s["classifier"]["epoch"]}; '
                     f'Macro-F1 validation {100*s["classifier"]["val_macro_f1"]:.2f}%.</li>' for s in job['seeds'])
    global_gain=100*(variants['classifier_tau05_global']['macro_f1_supported']['mean']-variants['ltsoups_tau1_global']['macro_f1_supported']['mean'])
    global_vs_baseline=100*(variants['classifier_tau05_global']['macro_f1_supported']['mean']-variants['baseline_release_global']['macro_f1_supported']['mean'])
    fixed_effect=100*(variants['classifier_tau05_fixed_rerank']['macro_f1_supported']['mean']-variants['classifier_tau05_global']['macro_f1_supported']['mean'])
    interpretation=(f'<h2>Diễn giải</h2><p>Classifier τ=0,5 tăng Macro-F1 toàn ảnh {global_gain:+.2f} điểm phần trăm '
                    f'so với τ=1 và {global_vs_baseline:+.2f} điểm so với baseline toàn ảnh. '
                    f'Áp dụng local head và λ cũ làm Macro-F1 thay đổi {fixed_effect:+.2f} điểm so với nhánh toàn ảnh mới.</p>'
                    '<p>Local head cũ được học kết hợp với logits của classifier τ=1. Kết quả phù hợp với khả năng nó không còn tương thích tốt với classifier mới; '
                    'đây chưa phải bằng chứng rằng reranker được học lại sẽ có kết quả tương tự. Thí nghiệm tiếp theo cần học lại local head và chọn λ bằng validation '
                    'trong output riêng. Run đối chứng này chỉ thay classifier và giữ toàn bộ phần còn lại cố định.</p>')
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Đối chứng classifier LT-Soups τ=0,5 — job 254390</title><style>
body{font:16px/1.6 "Segoe UI",Arial,sans-serif;max-width:1200px;margin:36px auto;padding:0 24px;color:#203044}
h1{font-size:29px}h2{font-size:22px;margin-top:32px}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border:1px solid #d5e0e8;padding:10px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf4f8}
.note{background:#eef6fb;padding:16px;border-left:4px solid #25628b}a{color:#125b92}code{overflow-wrap:anywhere}
</style><h1>Đối chứng classifier LT-Soups τ=0,5 — job 254390</h1>
<p>Đủ ba seed 406/407/408. Mỗi seed 7.504 ảnh test; Macro-F1 trên 111 nhãn có ground truth, cạnh tranh đủ 124 đầu ra.</p>
<div class="note"><b>Chỉ thay classifier.tau từ 1 sang 0,5.</b> Dùng đúng head trong merged.pt làm khởi tạo. Giữ nguyên cache, backbone, seed, batch512, LR1e-3, weight decay1e-4, EMA0,99, cosine schedule và 100 epoch. Local head và λ rerank cũ được giữ nguyên, không học lại hoặc chọn lại.</div>
<h2>Năm chỉ số test</h2><p>Đơn vị %, trung bình ± độ lệch chuẩn mẫu qua ba seed. Các kết quả mới được tính lại độc lập từ predictions.csv và khớp với metrics.json/CSV tổng hợp.</p>
<table><tr><th>Cấu hình</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th><th>F1 1–19</th><th>F1 20–99</th></tr>'''+rows+'''</table>
<h2>Chênh lệch</h2><p>Đơn vị điểm phần trăm, dùng số chưa làm tròn.</p><table><tr><th>Đối chứng</th><th>So với</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th><th>F1 1–19</th><th>F1 20–99</th></tr>'''+delta_rows+'''</table>
'''+interpretation+'''<h2>Chọn checkpoint bằng validation</h2><ul>'''+selected+'''</ul><p>Cả ba classifier được niêm phong trước khi chấm test. Không đổi split hoặc dùng test chọn epoch.</p>
<h2>Bảo toàn</h2><p>Đã kiểm tra độc lập SHA-256, kích thước và mtime của toàn bộ artifact trong run 237631, bao gồm đủ 90 checkpoint và các cache. Toàn bộ giữ nguyên. Baseline phát hành cũng được kiểm tra hash trước/sau. Đây là đối chứng classifier-only, không phải chạy lại toàn bộ LT-Soups với τ=0,5 ở mọi stage.</p>
<p><a href="verified_status_and_results.json">Audit dự đoán, từng seed và trạng thái Slurm</a> · <a href="comparison_five_metrics.json">Bảng so sánh có cấu trúc</a></p></html>'''
    report=path.parent/'results_report.html';report.write_text(html,encoding='utf-8')
    print(json.dumps({'report':str(report),'comparison':str(target),'variants':{
        name:{f:f'{100*v[f]["mean"]:.2f} ± {100*v[f]["std"]:.2f}' for f in FIELDS} for name,v in variants.items()},
        'comparisons':comparisons,'checks':job['control_checks']},ensure_ascii=False))


if __name__=='__main__':main()
