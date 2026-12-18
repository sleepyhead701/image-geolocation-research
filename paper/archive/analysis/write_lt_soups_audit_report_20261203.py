"""Build an evidence-backed report; does not edit training code or old results."""
from datetime import datetime, timedelta, timezone
from html import escape
import hashlib
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs/lt_soups_237631_implementation_audit_20261203_134014'


def read(name):
    return json.loads((OUT / name).read_text(encoding='utf-8'))


def main():
    snapshot = read('run_snapshot.json')
    numerical = read('numerical_validation_audit.json')
    protected = read('preservation_and_existing_controls.json')
    assert protected['all_unchanged'] and protected['protected_checkpoints'] == 90
    local_matches = {name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() == value['sha256']
                     for name, value in snapshot['source_files'].items()}
    assert all(local_matches.values())
    official = ROOT / 'research/lt_soups_official_20261201'
    commit = subprocess.check_output(['git', '-C', str(official), 'rev-parse', 'HEAD'], text=True).strip()
    assert commit == '6c028fdf249783590c10abe9158975743b56d20b'
    assert not subprocess.check_output(['git', '-C', str(official), 'status', '--porcelain'], text=True).strip()
    paper = ROOT / 'research/LT-Soups_2511.10683v2.pdf'
    tests = (OUT / 'tests.txt').read_text(encoding='utf-8')
    assert '9 passed' in tests
    fields = ('top1_accuracy', 'top5_accuracy', 'macro_f1_supported')
    means = {name: {field: statistics.mean(s['validation'][name][field] for s in numerical['seeds'])
                    for field in fields} for name in numerical['seeds'][0]['validation']}
    old = protected['existing_controls']['validation.csv']
    control_specs = read('frozen_controls_provenance.json')
    for seed in ('406','407','408'):
        a=control_specs['cosine_la_tau05'][seed]['experiment.json']
        b=control_specs['cosine_la_tau1'][seed]['experiment.json']
        assert a['config']==b['config'] and a['manifest_sha256']==b['manifest_sha256']
        assert a['cache_fingerprint']==b['cache_fingerprint'] and a['seed']==b['seed']
    prior_controls = {name: statistics.mean(float(row['macro_f1']) for row in old if row['variant'] == name)
                      for name in ('cosine_la_tau05', 'cosine_la_tau1')}
    findings = [
        {'priority':'P2', 'type':'experimental_confound',
         'title':'Chưa tách ảnh hưởng của τ=1 khỏi LT-Soups',
         'location':'configs/lt_soups_geolocation.json:10',
         'evidence':'Warm-up, LoRA và cRT đều dùng τ=1, trong khi baseline dùng τ=0,5; đối chứng frozen-head cũ và kiểm tra validation mới đều chỉ ra vấn đề cân bằng classifier.',
         'certainty':'Đã xác minh thay đổi cấu hình và kết quả; chưa cô lập nhân quả bằng retraining giữ mọi yếu tố khác cố định.',
         'recommendation':'Đầu tiên học lại chỉ classifier với τ=0,5 trên cache merged hiện có; giữ seed, khởi tạo, EMA, lịch học và backbone cố định. Dùng output mới và validation để chọn.'},
        {'priority':'P2', 'type':'paper_adaptation',
         'title':'Khởi tạo head khác paper; soup còn chứa thành phần head ngẫu nhiên',
         'location':'geofusion/lt_soups_suite.py:141',
         'evidence':'Paper/official dùng text feature để khởi tạo head. Bản hiện tại dùng anchor ngẫu nhiên chung, warm-up riêng từng subset rồi merge cả head. Phần anchor còn lại là λ³: 34,3% ở seed 406, 2,7% ở seed 407/408.',
         'certainty':'Đã xác minh khác biệt; bỏ riêng thành phần random trên validation không cải thiện Macro-F1 một cách nhất quán, nên không quy đây là nguyên nhân chính.',
         'recommendation':'Nếu cần nhánh sát paper, thêm text initialization làm một đối chứng riêng, giữ nguyên nhánh baseline-compatible và checkpoint cũ.'},
        {'priority':'P2', 'type':'sampling_design',
         'title':'Ba mức imbalance không có nhánh gần cân bằng',
         'location':'configs/lt_soups_geolocation.json:4',
         'evidence':'Cap 64/256/1024 tương ứng ρ=64/256/1024 vì train có lớp một ảnh. Paper bắt đầu chuỗi ở ρ=1. K-Means là thay đổi theo yêu cầu người dùng; chưa có training đối chứng Random tương ứng.',
         'certainty':'Khác biệt thiết kế đã xác minh; chưa chứng minh thay cap hay Random sẽ tăng điểm.',
         'recommendation':'Sau khi kiểm soát classifier/loss, khảo sát ba cap có mức đầu cân bằng hơn; chọn bằng validation, giữ đủ 124 lớp và split cũ.'},
        {'priority':'P2', 'type':'optimization_design',
         'title':'cRT chạy đủ nhưng validation chọn sớm; lịch học khác official',
         'location':'geofusion/lt_soups_train.py:63',
         'evidence':'cRT dùng LR 1e-3, batch 512, cosine theo epoch, không warm-up; official dùng lịch theo step có warm-up. Đã train 100 epoch nhưng chọn 0/23/1. Seed 406 giữ nguyên merged head vì không epoch nào cải thiện validation.',
         'certainty':'Lịch và các epoch đã xác minh. Không khẳng định chỉ giảm LR sẽ sửa được vấn đề.',
         'recommendation':'Dùng đối chứng classifier-only trên cache cũ để tách τ và LR/EMA; không ép chọn epoch 100 hoặc chọn checkpoint bằng test.'},
    ]
    report = {'checked_at':datetime.now(timezone(timedelta(hours=7))).isoformat(),
              'job_id':'237631','verdict':'NEEDS DISCUSSION',
              'confidence':{'mechanical_parity':'HIGH','causal_attribution':'MEDIUM'},
              'confirmed_arithmetic_bug':False,'findings':findings,
              'official_commit':commit,'paper_sha256':hashlib.sha256(paper.read_bytes()).hexdigest(),
              'local_matches_executed_source':local_matches,
              'validation_diagnostic_means':means,'old_frozen_validation_controls':prior_controls,
              'merge_max_abs_error':max(v for s in numerical['seeds'] for v in s['merge_max_abs_errors'].values()),
              'classifier_chosen_epochs':{s['seed']:s['classifier_chosen_epoch'] for s in numerical['seeds']},
              'protected_checkpoints_unchanged':90,'new_training_jobs_submitted':0,
              'new_test_policy_evaluations':0,'tests':'9 passed',
              'limits':['Head swapping is a diagnostic, not a matched training ablation.',
                        'Adding 0.5 log prior at inference is not equivalent to retraining with tau=0.5.',
                        'Validation diagnostic scores are not new test benchmark results.',
                        'Paper main results use full fine-tuning; LoRA adaptation was explicitly requested by the user.']}
    (OUT/'audit_findings.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

    def metrics_row(label, values):
        return '<tr><td>'+escape(label)+'</td>'+''.join(f'<td>{100*values[k]:.2f}</td>' for k in fields)+'</tr>'

    rows = ''.join(metrics_row(label,means[key]) for label,key in [
        ('Baseline head + baseline feature','baseline_head_baseline_features'),
        ('LT-Soups head + LT-Soups feature, cấu hình đã chọn','soup_selected_classifier_raw'),
        ('Baseline head + LT-Soups feature (chẩn đoán)','baseline_head_soup_features'),
        ('LT-Soups raw logits + 0,5 log prior (chẩn đoán)','diagnostic_add_half_logprior')])
    finding_rows=''.join('<tr><td>'+escape(f['priority'])+'</td><td>'+escape(f['title'])+'</td><td><code>'
                         +escape(f['location'])+'</code></td></tr>' for f in findings)
    details=''.join('<section><h3>'+escape(f['title'])+'</h3><p>'+escape(f['evidence'])+'</p><p><b>Mức chắc chắn:</b> '
                    +escape(f['certainty'])+'</p><p><b>Đề xuất:</b> '+escape(f['recommendation'])+'</p></section>' for f in findings)
    official_url='https://github.com/Masseeh/LT-Soups/blob/'+commit
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Audit LT-Soups 237631 — 03/12/2026</title><style>
body{font:16px/1.65 "Segoe UI",Arial,sans-serif;max-width:1080px;margin:44px auto;padding:0 28px;color:#203044;background:#fff}
h1{font-size:30px;line-height:1.25}h2{margin-top:36px;font-size:22px;color:#153e62}h3{font-size:18px;margin-bottom:8px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin:18px 0}th,td{padding:10px 12px;border:1px solid #d5dfe7;text-align:right}th:first-child,td:first-child{text-align:left}th{background:#eef4f8}
code{font-size:13px;overflow-wrap:anywhere}.lead{background:#eef6fb;border-left:4px solid #25628b;padding:16px 20px}.note{color:#536375;font-size:14px}a{color:#125b92}section{border-top:1px solid #e2e8ed;margin-top:24px;padding-top:12px}li{margin:6px 0}
</style><h1>Kiểm tra triển khai LT-Soups — job 237631</h1>
<p class="note">Ngày 03/12/2026, UTC+7. Đọc source đã chạy thật trên HPC, log, lịch sử validation và trọng số đã lưu. Không sửa source huấn luyện, checkpoint hay kết quả cũ.</p>
<div class="lead"><b>Kết luận:</b> Bằng chứng hiện tại tập trung vào classifier và cách cân bằng lớp. Đã kiểm tra đúng phép EMA, dấu LA và merge full delta LoRA. Kết quả chưa đủ để quy phần giảm điểm cho riêng thuật toán LT-Soups.</div>
<h2>Code Review</h2><p><b>Verdict:</b> NEEDS DISCUSSION. <b>Confidence:</b> cao với sự khớp phép toán và dữ liệu quan sát; trung bình với quy kết nguyên nhân. Chưa phát hiện lỗi số học P0/P1 trong đường chạy được kiểm tra.</p>
<h2>Summary</h2><p>Baseline dùng τ=0,5; run LT-Soups dùng τ=1 ở warm-up, LoRA và classifier re-training. Đây là lựa chọn theo official loss nhưng chưa có nhánh giữ τ=0,5 để tách riêng đóng góp Soups. Đối chứng frozen-head đã có từ trước cho thấy τ=0,5 đạt <b>65,94%</b> Macro-F1 validation, còn τ=1 đạt <b>55,95%</b> trên cùng cache và ba seed.</p>
<p>Điểm test đã công bố của run cũ vẫn giữ nguyên: baseline global 62,10% Macro-F1; LT-Soups global 56,68%; baseline + rerank 64,33%; LT-Soups + rerank 62,44%. Top-5 của LT-Soups là 96,55% so với 97,88%, khiến reranker không thể cứu các ảnh mà nhãn đúng đã bị loại khỏi danh sách ứng viên.</p>
<h2>Kiểm tra mới chỉ trên validation</h2><p>Trung bình ba seed 406/407/408, 7.495 ảnh mỗi seed, đơn vị %. Chỉ dùng các trọng số và cache đã có; không huấn luyện thêm.</p>
<table><thead><tr><th>Phép kiểm tra</th><th>Top-1</th><th>Top-5</th><th>Macro-F1</th></tr></thead><tbody>'''+rows+'''</tbody></table>
<p>Head baseline trên feature LT-Soups đạt 65,96%, gần mức 66,61% của baseline. Điều này là bằng chứng chống lại việc giải thích toàn bộ mức giảm bằng feature backbone bị hỏng. Phép hiệu chỉnh cố định <code>raw_logits + 0,5 × log(n_c / Σn)</code> nâng validation lên 66,69% Macro-F1; nó cho thấy điểm nhạy với cân bằng prior.</p>
<p><b>Giới hạn:</b> đổi head là chẩn đoán có ảnh hưởng đồng thích nghi giữa head và encoder. Thêm log prior khi suy luận không tương đương huấn luyện lại với τ=0,5 và không phải sửa một lỗi dấu LA. Không áp dụng các biến thể này vào checkpoint phát hành hoặc chấm test để chọn cấu hình.</p>
<h2>Findings</h2><table><thead><tr><th>Ưu tiên</th><th>Vấn đề thiết kế cần đối chứng</th><th>Vị trí</th></tr></thead><tbody>'''+finding_rows+'''</tbody></table>
<h2>Details</h2>'''+details+'''
<h2>Những phần đã xác minh khớp</h2><ul>
<li><b>Independent fine-tuning:</b> 18 thành viên, mỗi thành viên bắt đầu từ StreetCLIP pretrained, LoRA Q/V hai block cuối r=8, α=16. Warm-up chỉ dùng subset tương ứng.</li>
<li><b>EMA:</b> theo PyTorch official, lần đầu copy, sau đó 0,99 × cũ + 0,01 × mới. Công thức in trong paper và code đặt hệ số theo chiều khác nhau; bản này ưu tiên official implementation. Chưa có cơ sở đổi chiều EMA đang dùng.</li>
<li><b>LoRA merge:</b> tính ΔW=(α/r)BA riêng từng model, rồi average ΔW, không average A/B giữa các model. Reconstruct ba soup từ 18 checkpoint cho sai lệch tuyệt đối lớn nhất 1,49×10⁻⁸, phù hợp sai số float32. Bundle inference dùng đúng delta và classifier đã chọn.</li>
<li><b>Recursive WA:</b> tăng dần cap; <code>old_weight</code> là trọng số soup cũ theo paper. Trong <code>trainer.py</code>, <code>merge_lm</code> là hệ số model mới; đã phân biệt hai cách gọi này. Hai ứng viên 0,3/0,7 đều được kiểm tra.</li>
<li><b>LA:</b> CE(logits + τ log prior), prior theo subset ở stage 1, theo toàn bộ train ở cRT. Suy luận dùng raw logits, không trừ prior thêm lần nữa.</li>
<li><b>cRT:</b> backbone frozen, đủ 100 epoch mỗi seed. Best epoch là 0/23/1; epoch 0 là merged head được giữ lại vì validation tốt hơn các epoch sau, không có nghĩa stage 2 bị bỏ qua.</li>
<li><b>Split:</b> train 34.997, validation 7.495, test 7.504; 124 nhãn. Clustering và subset chỉ dùng train; mọi lựa chọn ba seed được niêm phong trước khi chạy đánh giá test cũ.</li>
<li><b>Kiểm thử:</b> 9 test của <code>tests/test_lt_soups.py</code> đạt, gồm parity EMA, exact LoRA merge trên HF CLIP nhỏ, LA, sampling, resume và quy trình seal.</li></ul>
<h2>Khác biệt hợp lệ nhưng không nên bỏ qua</h2><p>LoRA và K-Means là điều chỉnh theo yêu cầu. Kết quả chính của paper dùng full fine-tuning; Appendix A đã thử LoRA trước merge và báo 77,1 so với 77,2 của LoRA end-to-end trên TinyImageNet-LT. Vì vậy không có bảo đảm thêm Soups vào LoRA sẽ tăng điểm.</p>
<p>Appendix D dùng text-initialized cosine head, LR 3e-4, batch 128; script official hiện dùng LR 3e-5, 10 epoch và warm-up tối thiểu 20 step, trong khi appendix viết 100 step. Bản GeoLocation dùng LoRA 6 epoch, LR 1e-4, effective batch 32 để bám baseline; cRT dùng 1e-3/batch512/100 epoch. Các khác biệt này được ghi nhận từ trước nhưng vẫn cần kiểm chứng bằng đối chứng, không coi là bản tái lập nguyên xi.</p>
<h2>Recommendation</h2><ol>
<li>Giữ run 237631 làm thí nghiệm gốc. Trước tiên tận dụng cache của cả ba seed để chạy đối chứng <b>classifier-only τ=0,5</b>, giữ mọi yếu tố khác cố định. Việc này không cần train lại 18 LoRA hay trích feature.</li>
<li>Tách tiếp LR/EMA của cRT nếu cần; không thay τ, sampling, initialization và schedule cùng lúc rồi quy kết nguyên nhân.</li>
<li>Sau khi classifier ổn định, mới đối chứng text initialization, cap cân bằng hơn và K-Means so với Random. Giữ đủ 124 lớp, split, primary Macro-F1 và quy tắc seal trước test.</li>
<li>Mọi lần chạy mới phải có config/source/output riêng. <b>Trong đợt audit này chưa nộp job mới hoặc áp dụng bất kỳ thay đổi nào.</b></li></ol>
<h2>Bảo toàn và nguồn kiểm chứng</h2><p>Hash SHA-256, kích thước và mtime của <b>90 checkpoint</b> thuộc run LT-Soups không đổi sau kiểm tra. Ba bundle baseline cũng giữ nguyên hash qua phép chẩn đoán. Cả 13 source/config được so sánh đều khớp snapshot đã chạy; official checkout sạch và pin tại <code>'''+commit+'''</code>.</p>
<ul><li><a href="https://arxiv.org/pdf/2511.10683v2">Paper LT-Soups v2</a>: trang 6 (Algorithm 1), 23 (Appendix A), 26 (Appendix D).</li>
<li><a href="'''+official_url+'''/trainer.py">Official trainer.py</a>: data 111–208; text initialization 460–506; soup 789–984; EMA adaptation 985–1106.</li>
<li><a href="'''+official_url+'''/utils/losses.py">Official losses.py</a> và <a href="'''+official_url+'''/scripts/run_lt_soups.sh">script chạy</a>.</li>
<li><a href="audit_findings.json">Kết luận có cấu trúc</a>; <a href="numerical_validation_audit.json">số liệu chẩn đoán từng seed</a>; <a href="preservation_and_existing_controls.json">hash bảo toàn và đối chứng τ cũ</a>; <a href="frozen_controls_provenance.json">xác minh hai đối chứng τ có cùng cache, seed, cấu hình và split</a>; <a href="run_snapshot.json">snapshot log, lịch sử và source đã chạy</a>; <a href="tests.txt">log kiểm thử</a>.</li></ul>
</html>'''
    (OUT/'audit_report.html').write_text(html,encoding='utf-8')
    print(json.dumps({'report':str(OUT/'audit_report.html'),'findings':str(OUT/'audit_findings.json'),
                      'protected_checkpoints':90,'tests':'9 passed','source_unchanged':all(local_matches.values())}))


if __name__=='__main__':
    main()
