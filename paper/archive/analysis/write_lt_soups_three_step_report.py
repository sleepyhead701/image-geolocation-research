"""Combine completed statistics, checked job receipts and five-metric references."""
from datetime import datetime, timedelta, timezone
from html import escape
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')
NAMES = {'full_train': 'Một LoRA toàn bộ train + EMA + cRT + rerank',
         'random': 'LT-Soups Random Sampling + cRT τ=0,5 + rerank'}


def main():
    audit_path = max(ROOT.glob('outputs/lt_soups_matched_ablations_audit_*/verified_status_and_results.json'))
    stats_path = max(ROOT.glob('outputs/lt_soups_paired_statistics_*/paired_statistics.json'))
    receipt_path = ROOT/'artifacts/lt_soups_matched_ablations_20261207_164003.deployment.json'
    audit = json.loads(audit_path.read_text())
    stats = json.loads(stats_path.read_text())
    receipt = json.loads(receipt_path.read_text())
    result = {'checked_at_utc': audit['checked_at_utc'], 'seeds': [406,407,408],
        'statistics': stats, 'baseline': audit['baseline'], 'kmeans_reference': audit['kmeans_reference'],
        'jobs': audit['jobs'], 'queue': audit['queue'], 'accounting': audit['accounting'],
        'all_controls_complete': audit['all_controls_complete'],
        'protocol': {'train':34997,'validation':7495,'test':7504,'classes':124,'supported_test_labels':111,
            'warmup_epochs':100,'warmup_tau':1.0,'finetune_epochs':6,'finetune_tau':1.0,
            'finetune_ema_decay':.99,'classifier_epochs':100,'classifier_tau':.5,'classifier_ema_decay':.99,
            'local_epochs':60,'local_tau':.5,'lambda_grid':[0,.125,.25,.5,.75,1,1.5],
            'selection':'Validation Macro-F1 then Top-1; local ties prefer lower lambda and earlier epoch',
            'test_used_for_selection':False,'single_full_train_models':3,'random_subset_models':18,
            'random_only_config_change_vs_kmeans':'sampling',
            'full_train_merge':'One member, old_weight=0; identity, no ensemble or anchor shrinkage',
            'compute_note':'Random and K-Means share training budgets. Single full-train is a whole-pipeline control, not a compute-matched isolation of averaging alone.',
            'cohorts':'Unique image count per class across the original dataset; F1 includes all false positives'},
        'deployment':receipt,
        'input_proofs':{str(p.relative_to(ROOT)):{'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
                        for p in (audit_path,stats_path,receipt_path)}}
    rows = ''
    for label,key in [('Baseline phát hành','baseline'),('LT-Soups K-Means τ=0,5 + rerank học lại','kmeans_reference')]:
        values=audit[key]['statistics']
        rows += '<tr><td>'+escape(label)+'</td>'+''.join(
            f'<td>{100*values[f]["mean"]:.2f} ± {100*values[f]["std"]:.2f}</td>' for f in FIELDS)+'</tr>'
    pending = ''
    for job in audit['jobs']:
        variant=job['audited_results'].get('ltsoups_rerank')
        if job['complete']:
            values=variant['statistics']
            rows += '<tr><td>'+escape(NAMES[job['kind']])+'</td>'+''.join(
                f'<td>{100*values[f]["mean"]:.2f} ± {100*values[f]["std"]:.2f}</td>' for f in FIELDS)+'</tr>'
        else:
            rows += '<tr><td>'+escape(NAMES[job['kind']])+'</td><td colspan="5">Chưa hoàn thành đủ ba seed; chưa có kết quả tổng hợp.</td></tr>'
        pending += '<tr><td>'+escape(job['job_id'])+'</td><td>'+escape(NAMES[job['kind']])+'</td><td>'+escape(
            job.get('dependency_afterany') or 'Không có')+'</td><td>406 / 407 / 408</td></tr>'
    interval_rows=''
    for f in FIELDS:
        m=stats['metrics'][f];ci=m['conditional_group_bootstrap_95ci_pp'];hi=m['hierarchical_seed_group_bootstrap_95ci_pp']
        interval_rows += f'<tr><td>{escape(f)}</td><td>{m["observed_delta_pp"]:+.3f}</td><td>[{ci[0]:+.3f}; {ci[1]:+.3f}]</td><td>[{hi[0]:+.3f}; {hi[1]:+.3f}]</td></tr>'
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ba bước kiểm chứng LT-Soups</title><style>body{font:16px/1.6 "Segoe UI",Arial,sans-serif;max-width:1200px;margin:32px auto;padding:0 24px;color:#203044}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}td,th{padding:10px;border:1px solid #d5dfe7;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf4f8}h1{font-size:28px}h2{font-size:22px}pre{white-space:pre-wrap;background:#f4f7f9;padding:16px}</style>
<h1>Ba bước kiểm chứng LT-Soups</h1><p>Thời điểm kiểm tra UTC: '''+escape(audit['checked_at_utc'])+'''. Bước thống kê đã hoàn thành. Hai đối chứng đã được nộp; chỉ kết luận hoàn thành khi đủ ba seed và kiểm tra bảo toàn đầu vào thành công.</p>
<h2>1. Kết quả hiện có và kiểm định ghép cặp</h2><p>Đơn vị %, trung bình ± độ lệch chuẩn mẫu qua ba seed. Macro-F1 trên 111 nhãn có ground truth, giữ nguyên 124 đầu ra và 7.504 ảnh test. Hai nhóm F1 dựa trên số ảnh unique của lớp trong dataset gốc.</p>
<table><tr><th>Cấu hình</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th><th>F1 1–19</th><th>F1 20–99</th></tr>'''+rows+'''</table>
<p>10.000 bootstrap ghép cặp theo 7.474 nhóm ảnh thị giác, phân tầng theo lớp. Cùng lượt lấy mẫu cho hai phương pháp và mọi seed; tính metric từng seed rồi lấy trung bình. Conditional giữ ba seed cố định; hierarchical còn lấy mẫu lại ba cặp seed.</p>
<table><tr><th>Metric</th><th>Chênh lệch (điểm %)</th><th>95% CI conditional</th><th>95% CI hierarchical</th></tr>'''+interval_rows+'''</table>
<p>Macro-F1 tăng trung bình 0,291 điểm %, nhưng cả hai khoảng tin cậy chứa 0. Chưa đủ bằng chứng kết luận vượt baseline ổn định. Phép sign-flip hai phía theo seed có p=0,50; chỉ ba cặp seed nên p nhỏ nhất có thể là 0,25. Không coi 3 × 7.504 dự đoán là các mẫu độc lập. Khoảng cho metric phụ chưa điều chỉnh nhiều phép kiểm định.</p>
<h2>2. Đối chứng Random Sampling</h2><p>Giữ nguyên toàn bộ cấu hình LT-Soups K-Means cuối cùng, chỉ đổi sampling sang random không hoàn lại trong từng lớp. Ba cap 64/256/1024, hai mô hình mỗi cap, 18 lần fine-tune độc lập qua ba seed. Mọi subset đủ 124 lớp; chỉ dùng train để chọn ảnh.</p>
<h2>3. Đối chứng một mô hình toàn bộ train</h2><p>Mỗi seed học một LoRA mới trên đủ 34.997 ảnh train, cùng pretrained checkpoint. Giữ EMA, cRT và reranker; backbone cuối cùng đúng bằng mô hình đó, không trung bình với mô hình khác. Đây là đối chứng toàn bộ pipeline, không cân bằng tổng chi phí tính toán với sáu thành viên LT-Soups.</p>
<p>Cả hai: warmup 100 epoch τ=1; LoRA 6 epoch τ=1 và EMA=0,99; classifier 100 epoch τ=0,5 và EMA=0,99; local head 60 epoch τ=0,5. Chọn checkpoint và λ trên validation với dải 0; 0,125; 0,25; 0,5; 0,75; 1; 1,5. Chốt lựa chọn của cả ba seed trước khi chấm test.</p>
<table><tr><th>Job</th><th>Phương pháp</th><th>Chạy sau job</th><th>Seed</th></tr>'''+pending+'''</table>
<pre>'''+escape(audit['queue']['stdout'])+'''</pre><p>Hai job dùng lần lượt một H200 MIG 2g.35gb. Random dùng afterany, nên được gỡ phụ thuộc khi job toàn bộ train kết thúc, kể cả khi job đó lỗi. Không sửa job của người khác.</p>
<h2>Kiểm tra triển khai và dữ liệu</h2><p>Đã qua 11 kiểm thử trên HPC và preflight với đầu vào thật. Chỉ dọn 36 file wheel tải tạm của pip từ tháng 11 (2,74 GiB); giữ nguyên môi trường đã cài, checkpoint và kết quả cũ. Phép thử ghi/fsync 6 GiB đã thành công. Source mới có snapshot SHA-256; các run đầu ra tách riêng. Mỗi job kiểm tra lại hash/kích thước/mtime của các run LT-Soups cũ trước và sau, và xác minh baseline không đổi.</p>
<p><a href="three_step_status.json">Số liệu, cấu hình, receipt và bằng chứng</a> · <a href="'''+escape('../'+stats_path.parent.name+'/statistics_report.html')+'''">Báo cáo bootstrap chi tiết</a></p></html>'''
    stamp=datetime.now(timezone(timedelta(hours=7))).strftime('%Y%m%d_%H%M%S')
    out=ROOT/'outputs'/('lt_soups_three_steps_'+stamp);out.mkdir(parents=True,exist_ok=False)
    (out/'three_step_status.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    report=out/'report.html';report.write_text(html,encoding='utf-8')
    print(json.dumps({'report':str(report),'all_controls_complete':result['all_controls_complete']}))


if __name__=='__main__':
    main()
