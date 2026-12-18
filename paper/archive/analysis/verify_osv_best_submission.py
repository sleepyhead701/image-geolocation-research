"""Verify the single authorized OSV job and persist a short handover note."""
import json
from pathlib import Path
import sys

root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'hpc'))
import deploy_gated_v2 as h
receipt=json.loads((root/'artifacts/osv_best_settings_deployment.json').read_text())
result=h.remote_python(f'''
import json,re,subprocess
from pathlib import Path
from datetime import datetime,timezone
receipt={receipt!r}
text=subprocess.check_output(['scontrol','show','job',receipt['job_id'],'-o'],text=True)
def field(name):
 m=re.search(r'(?:^| )'+name+r'=(\\S+)',text);return m.group(1) if m else None
assert field('JobName')=='phucdt_osv_best'
assert field('Command')==str(Path(receipt['source'])/'hpc/train_osv_best_35gb.sbatch')
assert 'gres/gpu:2g.35gb=1' in field('ReqTRES')
assert 'cpu=4' in field('ReqTRES') and 'mem=48G' in field('ReqTRES')
if field('JobState')=='PENDING':
 assert field('Reason')=='Dependency' and receipt['wait_for_jobs']
 for job in receipt['wait_for_jobs']:assert job in field('Dependency')
states=subprocess.check_output(['sacct','-X','-nP','-j','91730,91734,'+receipt['job_id'],
 '--format=JobID,JobName,State,ExitCode,Elapsed'],text=True)
print(json.dumps({{'as_of_utc':datetime.now(timezone.utc).isoformat(),'job_id':receipt['job_id'],
 'state':field('JobState'),'reason':field('Reason'),'dependency':field('Dependency'),
 'resources':field('ReqTRES'),'source':receipt['source'],'output':receipt['output'],
 'single_gpu_job_verified':True,'related_job_status':states}}))
''',timeout=90)
folder=root/'analysis/osv_best_transfer_20261122';folder.mkdir(exist_ok=True)
(folder/'submission_verification.json').write_text(json.dumps(result,indent=2),encoding='utf8')
(folder/'progress.json').write_text(json.dumps({'stage':'submitted','job':receipt,
    'verification':result,'all_results_complete':False,
    'scope':'One newly authorized OSV-only job; cancelled GeoGuessr baselines stay cancelled'},indent=2),encoding='utf8')
policy_path=root/'analysis/geoguessr_report_20261120/queue_policy_current.json'
policy=json.loads(policy_path.read_text(encoding='utf8'))
policy['additional_explicit_authorization_20261122']={'job_id':receipt['job_id'],
    'task':'OSV-only training using configuration transferred from the best observed GeoGuessr StreetCLIP variant',
    'one_job_only':True,'wait_for_existing_jobs':receipt['wait_for_jobs'],
    'postponed_geoguessr_benchmarks_stay_cancelled':True}
policy_path.write_text(json.dumps(policy,ensure_ascii=False,indent=2),encoding='utf8')
notes=root/'outputs/osv_best_settings_20261122';notes.mkdir(exist_ok=True)
text=f'''JOB OSV STREETCLIP BEST SETTINGS

Job: {receipt['job_id']}; trạng thái xác minh: {result['state']}.
Dependency: {receipt['dependency']}; chờ Qwen8 kết thúc. Không tạo lại các job đối chứng đã hủy.
Nguồn khởi tạo: StreetCLIP chính thức; LoRA và head mới; không checkpoint GeoGuessr.
Giữ nguyên 100.000 train, 10.000 spatial validation, 10.000 official test OSV đã khóa.
Chuyển cấu hình LoRA 672 + cosine LA + E2 rerank + XAI dense của thử nghiệm GeoGuessr sang OSV.
Sửa preprocessing: không che giao diện GeoGuessr trên ảnh OSV; vẫn che footer geotag 14/224.
Chạy ba seed 406/407/408 lần lượt trong một job, một MIG H200 2g.35gb, 4 CPU, RAM host 48GB.
29 kiểm thử HPC đạt; có preflight GPU thực tế trước huấn luyện khi job được cấp GPU.

Bốn cấu hình: global, e2_rerank, uniform_dense, xai_dense.
Mọi checkpoint/lambda chọn bằng validation; cả ba seed khóa lựa chọn trước khi đánh giá test.
Đây là chuyển cấu hình, không bảo đảm sẽ tăng hơn OSV 64,17% hoặc đạt GeoGuessr 64,93%.
Nhóm 1–19 và 20–99 theo metadata GeoGuessr cũ; không được hiểu là độ hiếm trên OSV.

Kết quả: {receipt['output']}
Log: {receipt['log']}
Error log: {receipt['error_log']}
Mô tả chi tiết: OSV_BEST_SETTINGS_20261122.md
'''
(notes/'Nhat_ky_OSV_best_settings.txt').write_text(text,encoding='utf8')
h.upload(notes/'Nhat_ky_OSV_best_settings.txt',h.REMOTE_ROOT+'/logs/osv_best_settings_111559_note.txt')
print(json.dumps(result,indent=2))
