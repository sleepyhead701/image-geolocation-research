"""Normalize audited evidence and retain a complete, scoped experiment ledger."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
DELIVERY=ROOT/'output/nckh_bo_sung_sau_XAI_20261211'
DELIVERY.mkdir(parents=True,exist_ok=True)


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path,value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def csv_save(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8-sig',newline='') as h:
        w=csv.DictWriter(h,fieldnames=keys);w.writeheader();w.writerows(rows)


PURPOSE={
 '16968':'Occlusion cho checkpoint LoRA 672', '20182':'Grad-CAM chuẩn, contrastive và đối chứng occlusion',
 '23357':'LoRA 672 kết hợp classwise rerank', '26051':'Linear CE/LA, hai backbone và năm mức tau',
 '65542':'Linear LA kết hợp classwise rerank', '65755':'XAI chọn crop và dense pooling, tám nhánh mới',
 '66091':'Chuẩn bị OSV external lần đầu, hết RAM', '66206':'Đánh giá OSV external, hủy do dependency',
 '66806':'Chuẩn bị OSV external, sửa bộ nhớ', '66808':'Đánh giá chuyển miền trên 167.048 ảnh OSV',
 '67030':'Chuẩn bị pilot OSV, kiểm tra metadata lỗi', '67032':'Train pilot OSV cũ, hủy trước chạy',
 '67034':'Tổng hợp pilot OSV cũ, hủy trước chạy', '76221':'Chuẩn bị pilot OSV bản sửa, tải ảnh timeout',
 '76223':'Train pilot OSV thay thế, hủy do dependency', '76225':'Tổng hợp pilot thay thế, hủy do dependency',
 '76768':'Chuẩn bị OSV 100k/10k/10k, tải ảnh lỗi', '76770':'Trainer khởi tạo GeoGuessr, được thay thế',
 '76772':'Tổng hợp trainer GeoGuessr, được thay thế', '77504':'Trainer khởi tạo StreetCLIP gốc, dependency hỏng',
 '81243':'Sửa HTTP Range/retry và hoàn tất dữ liệu OSV', '81245':'Train OSV từ pretrained gốc, đủ ba seed',
 '91668':'Tái lập pipeline phát hành, seed 406', '91670':'Tái lập pipeline phát hành, seed 407',
 '91672':'Tái lập pipeline phát hành, seed 408', '91724':'Chuẩn bị Qwen3-VL-2B',
 '91726':'Đánh giá Qwen3-VL-2B, hủy khi mới có 414 ảnh', '94874':'Qwen3-VL-2B tiếp tục, hủy trước chạy',
 '91728':'Chuẩn bị Qwen3-VL-4B', '91730':'Đánh giá Qwen3-VL-4B đủ 7.504 ảnh',
 '91732':'Chuẩn bị Qwen3-VL-8B', '91734':'Đánh giá Qwen3-VL-8B đủ 7.504 ảnh',
 '91736':'Chuẩn bị LLaVA-NeXT Mistral', '91738':'Đánh giá LLaVA-NeXT Mistral đủ 7.504 ảnh',
 '91781':'Môi trường legacy benchmark, đã hủy', '91965':'Môi trường PEFT cho benchmark, đã hủy',
 '92171':'Tổng hợp đầy đủ 17 hệ thống, đã hủy', '111559':'OSV best settings và dense XAI, hủy trước chạy',
 '137434':'GeoReasoner native triển khai đầu, thất bại', '154654':'GeoReasoner recipe cũ, native và likelihood124',
 '162965':'GeoReasoner alignment trung gian, hủy sau 2 phút 44',
 '162968':'GeoReasoner sửa adapter/template, đủ hai track',
 '224941':'Linear CE và classwise rerank', '225854':'Fusion gate học trọng số bốn crop',
 '225856':'Fusion gate có thông tin ứng viên', '225858':'CLAHE crop lần đầu, thất bại quota',
 '234058':'CLAHE phục hồi, hoàn tất ba seed', '237631':'LT-Soups K-Means, tau 1, đủ ba seed',
 '254390':'LT-Soups học lại classifier tau 0,5', '254421':'LT-Soups học lại reranker theo classifier mới',
 '308696':'Đối chứng một LoRA toàn train, lỗi metadata seed 407',
 '308698':'LT-Soups Random, đang hold, chưa train',
 '311672':'Chuỗi 15 pipeline: chuẩn bị, hủy trước chạy', '311674':'Chuỗi 15 pipeline: đánh giá, hủy trước chạy',
 '311897':'StreetCLIP text zero-shot đủ 7.504 ảnh', '322256':'Phục hồi đối chứng full-train, hoàn tất ba seed',
 '322883':'Baseline cùng seed và consistency regularization',
 '352287':'StreetCLIP thêm giám sát dấu hiệu địa lý, seed 406',
}


def purpose(row):
    if row['JobIDRaw'] in PURPOSE:return PURPOSE[row['JobIDRaw']]
    names={'llava_vicuna':'LLaVA-NeXT Vicuna','llava_llama3':'LLaVA-NeXT Llama3',
           'internvl1':'InternVL2.5-1B','internvl4':'InternVL2.5-4B','internvl8':'InternVL2.5-8B',
           'globe':'GLOBE country-prompt','gaea':'GAEA country-prompt','geoclip':'GeoCLIP',
           'plonk':'PLONK','siglip2':'SigLIP 2 matched probe','dinov2':'DINOv2 matched probe',
           'streetclip':'StreetCLIP zero-shot trong campaign cũ'}
    for key,label in names.items():
        if key in row['JobName']:
            return ('Chuẩn bị ' if row['JobName'].endswith('_dow') else 'Đánh giá ')+label+', đã hủy'
    return row['JobName']


def main():
    metadata=read(HERE/'server_metadata.json')
    audit=read(HERE/'independent_prediction_audit.json')
    osv_audit=read(HERE/'independent_osv_audit.json')
    assert all(r['status']=='passed' for r in audit['results']+osv_audit['results'])
    raw=[]
    raw.extend(read(HERE/'server_inventory.json')['project_jobs'])
    raw.extend(read(HERE/'slurm_known_jobs.json')['rows'])
    raw.extend(read(HERE/'slurm_chat_extra_jobs.json')['rows'])
    raw.extend(read(HERE/'additional_slurm_and_exports.json')['extra_jobs'])
    jobs={};excluded=[]
    for row in raw:
        source=row['WorkDir']+' '+row['SubmitLine']
        owned=(any(root in source for root in ['/datastore/binhvp/DinhThienPhuc','/datastore/binhvp/phucdt'])
               and row['JobName'].startswith(('phuc','geo_')))
        if not owned:
            excluded.append(row['JobIDRaw']);continue
        if row['Submit']<'2026-11-13T00:00:00':continue
        jobs[row['JobIDRaw']]={**row,'purpose':purpose(row)}
    ledger=sorted(jobs.values(),key=lambda x:(x['Submit'],int(x['JobIDRaw'].split('_')[0])))
    csv_save(DELIVERY/'Danh_muc_tat_ca_job.csv',ledger)
    save(HERE/'scoped_jobs.json',ledger)
    save(HERE/'excluded_other_project_identifiers.json',sorted(set(excluded)))

    summaries=read(HERE/'all_summary_rows.json')
    selected=[]
    for row in summaries:
        suite=row['source'].split('/runs/')[1].split('/')[0]
        dates=re.findall(r'2026\d{4}',suite)
        if not dates or dates[0]<'20261113':continue
        selected.append({**row,'suite':suite})
    csv_save(DELIVERY/'Tat_ca_bien_the_va_nam_chi_so.csv',selected)
    # Physical files and repeated reference copies remain traceable, not counted as independent training.
    per_seed=[]
    for row in audit['results']+osv_audit['results']:
        suite=row['path'].split('/runs/')[1].split('/')[0]
        dates=re.findall(r'2026\d{4}',suite)
        if not dates or dates[0]<'20261113':continue
        per_seed.append({'suite':suite,'metrics_path':row['path'],'predictions_path':row['predictions'],
                         'samples':row['samples'],'supported_labels':row['supported_labels'],
                         **row['recomputed'],'metrics_sha256':row['metrics_sha256'],
                         'predictions_sha256':row['predictions_sha256'],
                         'rank_identity_sha256':row['rank_identity_sha256']})
    csv_save(DELIVERY/'Chi_tiet_tung_seed_va_ban_du_doan.csv',per_seed)
    reports=read(HERE/'report_catalog.json')
    for p in sorted(ROOT.glob('*.md')):
        if p.name.startswith(('STREETCLIP','OSV_','GEOPAPER','GRADCAM','BAN_GIAO','EXTERNAL_')):
            reports.append({'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,
                            'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'modified_utc':''})
    csv_save(DELIVERY/'Danh_muc_bao_cao_va_nguon.csv',reports)
    save(HERE/'extended_report_catalog.json',reports)
    survey=read(ROOT/'outputs/paper_pipeline_survey_20261207/survey_and_execution.json')['papers']
    state={
      'earthvision':'Qwen4, Qwen8, LLaVA-Mistral đã đủ test; các model khác chưa đủ',
      'georeasoner':'Đủ hai track ở 162968; có sửa adapter/template và parser được công bố',
      'streetclip':'Supervised ba seed và text zero-shot 311897 đã hoàn tất',
      'ltsoups':'K-Means và full-train đã xong; Random 308698 vẫn hold',
      'plonk':'Checkpoint và sampler CPU đã kiểm tra; chưa có full-test GPU',
      'siglip2':'Frozen classifier có trong báo cáo trước; matched probe mới chưa chạy',
      'dinov2':'Frozen classifier có trong báo cáo trước; matched probe mới chưa chạy',
      'gaea':'Chưa có full-test; campaign hủy và tải base bị quota',
      'globe':'Đã chuẩn bị, chưa có full-test',
      'hologeo':'Đã khảo sát checkpoint; job campaign bị hủy trước chạy',
      'geoagent':'Đã khảo sát checkpoint; job campaign bị hủy trước chạy',
      'geoclip':'Đã khảo sát, job benchmark hủy; chưa có full-test',
    }
    for paper in survey:
        paper['report_status']=state.get(paper['key'],'Chỉ khảo sát/kiểm tra điều kiện tái lập; chưa chạy full pipeline')
    csv_save(DELIVERY/'Khao_sat_27_nhom_cong_trinh.csv',survey)
    save(HERE/'survey_current_for_report.json',survey)
    proof={
      'cutoff_utc':metadata['checked_at_utc'],
      'baseline_report':'output/nckh_tong_hop_20261113/Bao_cao_NCKH_cap_nhat_20261113.docx',
      'scope':'Work after the 13-Nov report, whose results ended at 12-Nov; retained earlier rows are explicitly comparators.',
      'job_count':len(ledger),'job_states':dict(Counter(r['State'].split(' by ')[0] for r in ledger)),
      'physical_geoguessr_metric_files_audited':len(audit['results']),
      'physical_osv_metric_files_audited':len(osv_audit['results']),
      'all_prediction_audits_passed':True,
      'unique_geoguessr_prediction_file_hashes':len({r['predictions_sha256'] for r in audit['results']}),
      'unique_geoguessr_rankings':len({r['rank_identity_sha256'] for r in audit['results']}),
      'post_cutoff_physical_prediction_records_in_csv':len(per_seed),
      'post_cutoff_summary_rows_including_reference_copies':len(selected),
      'reports_and_method_notes_catalogued':len(reports),
      'project_conversation_sources':len(read(HERE/'chat_source_inventory.json')),
      'project_messages_extracted':len(read(HERE/'chat_messages.json')),
      'new_gpu_jobs_submitted_for_report':0,
      'warning':'Metric files, copied reference rows, seed repetitions, Slurm jobs and distinct experiments are different counting units.'}
    save(HERE/'report_coverage.json',proof)
    save(DELIVERY/'Kiem_chung_pham_vi_bao_cao.json',proof)
    print(json.dumps(proof,ensure_ascii=False))


if __name__=='__main__':main()
