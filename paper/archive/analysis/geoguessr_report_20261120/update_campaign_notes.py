"""Keep the user's short deployment notes aligned with verified HPC receipts."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2];analysis=Path(__file__).parent
campaign=json.loads((analysis/'campaign.json').read_text(encoding='utf8'))
snapshot=json.loads((analysis/'current_run_snapshot.json').read_text())
report=json.loads((root/'artifacts/geobench_report_deployment.json').read_text())
fix=json.loads((root/'artifacts/geobench_qwen_pixel_budget_fix.json').read_text())
output=root/'outputs/geobench_campaign_20261121';output.mkdir(exist_ok=True)
jobs=list(campaign['jobs'])+[
    {'model':'qwen2','job_id':fix['old_job_id'],'stage':'superseded_pixel_budget'},
    {'model':'final_report','job_id':report['job_id'],'stage':'report'}]
with (output/'Danh_sach_job.csv').open('w',encoding='utf8',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=['model','job_id','stage']);writer.writeheader();writer.writerows(jobs)
metrics=[]
for item in snapshot['completed_results']:
    if item.get('model')!='ours':continue
    values=[100*item[k] for k in ('top1','top5','macro_f1','f1_1_19','f1_20_99')]
    metrics.append('Seed '+str(item['seed'])+': '+', '.join(f'{v:.2f}%' for v in values))
notes=f'''NHẬT KÝ TRIỂN KHAI BENCHMARK GEOGUESSR

Phương pháp chính theo lựa chọn của bạn: StreetCLIP + LoRA 672x294 + cosine LA tau=0.5 + rerank Top-5 theo ứng viên.
Mốc lịch sử trong workbook 17/11: Macro-F1 64,32%. Không tự đổi sang cấu hình khác.
Dùng đầy đủ 34.997 train, 7.495 validation và 7.504 test của split theo nhóm ảnh thị giác; tổng 49.996 ảnh duy nhất, 124 nhãn đầu ra.
Khởi tạo encoder từ StreetCLIP gốc; học mới head, LoRA và reranker qua ba seed 406/407/408.
Không huấn luyện trên test. Mọi run cũ được giữ nguyên.

16 đối chứng: chín VLM trong benchmark EarthVision 2026; GLOBE, GAEA, GeoCLIP, PLONK, StreetCLIP zero-shot, SigLIP 2 và DINOv2.
Khảo sát lưu 50 paper, có ghi chú cơ chế và điều kiện áp dụng cho 29 paper gần phương pháp.
Đã đạt 27 kiểm thử; gồm kiểm thử luồng tổng hợp đủ 17 cấu hình, resume, metrics, prediction audit, processor và adapter.
Đã kiểm tra môi trường, ba InternVL trên meta tensors, cùng ánh xạ đủ 392 tensor GAEA.

Các việc bổ sung trong lần tiếp tục này:
- Sửa bộ tổng hợp đọc đúng complete.json riêng của từng seed.
- Tính lại cả năm chỉ số từ file dự đoán từng ảnh, đối chiếu nhãn thật từ manifest; yêu cầu đủ 7.504 ảnh duy nhất.
- Hai seed đã hoàn tất đều khớp đủ năm chỉ số; checkpoint xuất ra khớp từng tensor LoRA, hai head và lambda đã huấn luyện.
- Thêm sơ đồ pipeline và giải thích rõ giới hạn Top-5, logit adjustment, crop và các đối chứng khác điều kiện pretraining.
- Phát hiện fast processor Qwen bỏ qua max_pixels: sửa size.longest_edge và kiểm tra image grid trước từng ảnh.
- Chỉ thay Qwen 91726 bằng {fix['new_job_id']}; dự đoán dở dang cũ vẫn lưu, không trộn với run mới. Ba job LoRA 91668/91670/91672 không bị ngắt.

Trạng thái ghi nhận tại {snapshot['as_of_utc']}:
Thứ tự chỉ số dưới đây: Top-1, Top-5, Macro-F1, F1 nhóm 1–19, F1 nhóm 20–99.
{chr(10).join(metrics)}
Chưa có trung bình đủ ba seed và chưa có bảng benchmark cuối.
Xem trạng thái chi tiết trong analysis/geoguessr_report_20261120/current_run_snapshot.json.

Job {report['job_id']} chờ các job đánh giá hợp lệ, kiểm tra 23 checkpoint thuộc 17 cấu hình rồi mới xuất báo cáo HTML tự chứa.
Đường dẫn báo cáo khi hoàn tất: {report['report']}
Toàn bộ code, dữ liệu và môi trường mới trên HPC nằm trong /datastore/binhvp/DinhThienPhuc.
Các dòng log osv_lora là tên trainer tái sử dụng; các job này đọc GeoGuessr data/compressed_dataset.
VLM lưu dự đoán từng ảnh; các worker có cơ chế tự requeue trước giới hạn Slurm và tiếp tục từ nhật ký đúng protocol.

Lấy báo cáo và checkpoint sau khi job báo cáo hoàn tất:
.venv/Scripts/python.exe hpc/fetch_geobench_report.py
Bản Word chỉ được dựng từ báo cáo hoàn tất, rồi render và kiểm tra dàn trang trước khi giao.

Kiểm tra các job của đợt này:
squeue -j {','.join(campaign['evaluation_jobs']+[report['job_id']])} -o "%.10i %.28j %.12T %.12M %R"
'''
(output/'Nhat_ky_trien_khai.txt').write_text(notes,encoding='utf8')
progress=json.loads((analysis/'progress.json').read_text())
progress.update(current_status=snapshot,report_job=report,tests_passed=27,
    final_report_exists=False,report_auto_queued=True,
    completed_export_checks='Seeds 406 and 407: exact LoRA/head/lambda/native-weight match',
    prediction_audit='Seeds 406 and 407: all five metrics recomputed and matched',
    processor_fix={'superseded':fix['old_job_id'],'replacement':fix['new_job_id']},
    notes_file=str(output/'Nhat_ky_trien_khai.txt'))
(analysis/'progress.json').write_text(json.dumps(progress,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'notes':str(output/'Nhat_ky_trien_khai.txt'),'listed_jobs':len(jobs),'tests_passed':27}))
