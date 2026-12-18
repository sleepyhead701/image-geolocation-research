"""Verify the final report and assemble a traceable, project-scoped delivery."""
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import zipfile

import fitz
from docx import Document

from report_model import normalized_content, ROOT, HERE, OUT


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows(path):
    with Path(path).open(encoding='utf-8-sig', newline='') as handle:
        return list(csv.DictReader(handle))


def main():
    docx_path = OUT/'Bao_cao_NCKH_bo_sung_sau_XAI_20261211.docx'
    pdf_path = docx_path.with_suffix('.pdf')
    content = normalized_content()
    document = Document(docx_path)
    tables = [b for b in content if b['kind']=='table']
    assert len(tables)==len(document.tables)==25
    assert len(document.inline_shapes)==4
    for actual, expected in zip(document.tables, tables):
        wanted=[expected['headers']]+[[str(x) for x in r] for r in expected['rows']]
        observed=[[c.text.replace('\u200b','') for c in row.cells] for row in actual.rows]
        assert observed==wanted, expected['title']
    for block in content:
        if block['kind'] in ('title','subtitle','heading','p','bullet','equation','reference'):
            assert any(p.text.startswith(block['text']) for p in document.paragraphs), block['text'][:100]
    references=[b['url'] for b in content if b['kind']=='reference']
    actual_urls=[r.target_ref for r in document.part.rels.values() if r.reltype.endswith('/hyperlink')]
    assert Counter(actual_urls)==Counter(references) and len(references)==10

    jobs=read(HERE/'scoped_jobs.json')
    catalog=read(HERE/'extended_report_catalog.json')
    survey=read(HERE/'survey_current_for_report.json')
    assert len(jobs)==82 and len({j['JobIDRaw'] for j in jobs})==82
    assert len(catalog)==38 and len(survey)==27
    for source in catalog:
        assert sha(ROOT/source['path'])==source['sha256'], source['path']
    source_report=next(x for x in catalog if x['path']=='output/nckh_tong_hop_20261113/Bao_cao_NCKH_cap_nhat_20261113.docx')
    job_table=next(t for t in tables if t['title'].startswith('Bảng A1'))
    assert {r[0] for r in job_table['rows']}=={j['JobIDRaw'] for j in jobs}
    assert len(next(t for t in tables if t['title'].startswith('Bảng B1'))['rows'])==38
    assert len(next(t for t in tables if t['title'].startswith('Bảng C1'))['rows'])==27

    pdf=fitz.open(pdf_path)
    assert len(pdf)==29
    page_info=[]; flags=[]; full_text=[]
    for i,page in enumerate(pdf,1):
        text=page.get_text()
        assert '\ufffd' not in text and len(text)>200, (i,'glyph or blank-page issue')
        footer=page.get_text(clip=fitz.Rect(0,page.rect.height-48,page.rect.width,page.rect.height)).strip()
        assert footer==str(i), (i,footer)
        for b in page.get_text('blocks'):
            if b[0]<0 or b[1]<0 or b[2]>page.rect.width+.5 or b[3]>page.rect.height+.5:
                flags.append({'page':i,'bbox':list(b[:4])})
        page_info.append({'page':i,'chars':len(text),'blocks':len(page.get_text('blocks'))})
        full_text.append(text)
    assert not flags, flags
    pdf_text='\n\f\n'.join(full_text)
    for j in jobs:
        assert re.search(r'(?<!\d)'+j['JobIDRaw']+r'(?!\d)',pdf_text), j['JobIDRaw']
    (HERE/'final_pdf_text.txt').write_text(pdf_text,encoding='utf-8')
    save(HERE/'pdf_qa.json',{'pages':29,'layout_flags':flags,'page_summaries':page_info})

    geo_audit=read(HERE/'independent_prediction_audit.json')
    osv_audit=read(HERE/'independent_osv_audit.json')
    audits=geo_audit['results']+osv_audit['results']
    assert len(geo_audit['results'])==266 and len(osv_audit['results'])==12
    assert all(x['status']=='passed' and not x['mismatches'] for x in audits)
    by_path={x['path']:x for x in audits}
    summaries=rows(OUT/'Tat_ca_bien_the_va_nam_chi_so.csv')
    assert len(summaries)==61
    alias_base='/datastore/binhvp/DinhThienPhuc/runs/'
    alias={
        'baseline_release_6433':('geobench_20261121_143145/ours','test'),
        'baseline_release_global':('lt_soups_geolocation_20261201_171212','baseline_release_global'),
        'ltsoups_tau1_global':('lt_soups_geolocation_20261201_171212','ltsoups_global'),
        'ltsoups_tau1_rerank':('lt_soups_geolocation_20261201_171212','ltsoups_rerank'),
        'classifier_tau05_fixed_rerank':('lt_soups_classifier_tau05_20261203_140354','classifier_tau05_fixed_rerank'),
    }
    aggregate_proof=[]
    fields=['top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99']
    for row in summaries:
        root=row['source'].rsplit('/',1)[0]+'/'
        family=row.get('family','')
        candidates=[x for x in audits if x['path'].startswith(root) and row['variant'] in x['path'][len(root):].split('/')
                    and (not family or family in x['path'].split('/'))]
        copied=False
        if len(candidates)!=int(row['runs']):
            src,variant=alias[row['variant']]
            root=alias_base+src+'/'
            candidates=[x for x in audits if x['path'].startswith(root) and variant in x['path'][len(root):].split('/')]
            copied=True
        assert len(candidates)==int(row['runs'])==3, (row['source'],row['variant'])
        for field in fields:
            values=[x['recomputed'][field] for x in candidates]
            assert abs(statistics.mean(values)-float(row[field+'_mean']))<1e-10
            assert abs(statistics.stdev(values)-float(row[field+'_std']))<1e-10
        aggregate_proof.append({'summary_source':row['source'],'variant':row['variant'],'family':family,
                               'copied_reference_resolved':copied,'audited_metric_paths':[x['path'] for x in candidates],
                               'all_five_means_and_sample_standard_deviations_match':True})
    save(HERE/'aggregate_summary_audit.json',aggregate_proof)

    detail=rows(OUT/'Chi_tiet_tung_seed_va_ban_du_doan.csv')
    assert len(detail)==173
    for row in detail:
        original=by_path[row['metrics_path']]
        assert row['metrics_sha256']==original['metrics_sha256']
        assert row['predictions_sha256']==original['predictions_sha256']
        for field in fields:
            if original['recomputed'][field] is None:
                assert row[field]=='', (row['metrics_path'],field)
            else:
                assert abs(float(row[field])-original['recomputed'][field])<1e-14
    paired_index=read(HERE/'paired_inputs_index.json')
    for item in paired_index.values():
        for key in ['predictions','metrics']:
            assert sha(HERE/'paired_inputs'/item[key])==item[key+'_sha256']

    before=ROOT/'tmp/pdfs/report_after_xai_20261211/final_render'
    final=ROOT/'tmp/pdfs/report_after_xai_20261211/release_render'
    changed=[i for i in range(1,30) if sha(before/f'page-{i:02d}.png')!=sha(final/f'page-{i:02d}.png')]
    assert changed==[16,26,28,29]
    # All first-candidate pages were visually inspected; these four changed pages
    # were inspected again after the final wording and reference-pagination edit.
    verification={
        'verified_at_utc':datetime.now(timezone.utc).isoformat(),
        'source_cutoff_utc':read(HERE/'report_coverage.json')['cutoff_utc'],
        'report_docx_sha256':sha(docx_path),'report_pdf_sha256':sha(pdf_path),
        'pdf_pages':29,'native_word_tables':25,'embedded_figures':4,'reference_hyperlinks':10,
        'all_final_pages_visually_inspected':True,'final_changed_pages_reinspected':changed,
        'pdf_blank_pages_missing_glyphs_or_outside_canvas_blocks':0,
        'word_tables_exactly_match_evidence_backed_content_model':True,
        'scoped_slurm_jobs':82,'job_state_counts':dict(Counter(j['State'].split()[0] for j in jobs)),
        'catalogued_reports_unchanged':38,'baseline_report_sha256_unchanged':source_report['sha256'],
        'survey_groups':27,'geoguessr_prediction_audits_passed':266,'osv_prediction_audits_passed':12,
        'summary_rows_verified_against_audited_seed_predictions':61,
        'all_five_summary_means_and_sample_standard_deviations_match':True,
        'post_cutoff_seed_records_verified':173,'paired_prediction_metric_pairs_hash_verified':12,
        'new_gpu_jobs_submitted':0,
        'limits':'Counts refer to accessible project records. Summary copies, metric files, seed repetitions, Slurm jobs and independent training experiments are distinct units. Test is an already-used development test; paired analyses are post hoc.'
    }
    save(HERE/'final_verification.json',verification)
    evidence=OUT/'Bang_chung_doi_chieu';evidence.mkdir(exist_ok=True)
    for name in ['independent_prediction_audit.json','independent_osv_audit.json','new_paired_statistics.json',
                 'aggregate_summary_audit.json','scoped_jobs.json','extended_report_catalog.json',
                 'paired_inputs_index.json','report_coverage.json']:
        (evidence/name).write_bytes((HERE/name).read_bytes())
    save(OUT/'Kiem_tra_cuoi_cung.json',verification)
    metadata=read(HERE/'server_metadata.json')
    selected_paths=set(by_path)
    selected_paths.update(row['source'] for row in summaries)
    selected_paths.update(alias_base+x for x in [
        'geographic_cue_pilot_20261210_review_v2/comparison.json',
        'geographic_cue_pilot_20261210_review_v2/labels/quality_report.json',
        'geographic_cue_pilot_20261210_review_v2/complete.json',
        'consistency_pilot_20261208_155340/comparison.json',
        'consistency_pilot_20261208_155340/complete.json',
        'lt_soups_matched_ablations_20261207_164003_full_train/complete.json'])
    assert selected_paths.issubset(metadata['contents']), sorted(selected_paths-set(metadata['contents']))
    selected={k:metadata['contents'][k] for k in sorted(selected_paths)}
    save(evidence/'Metric_va_tong_hop_goc_HPC.json',{
        'snapshot_checked_at_utc':metadata['checked_at_utc'],'contents':selected,
        'note':'Only project metric, summary and selected completion/quality artifacts. The sha256 belongs to the original server file; JSON data is decoded.'})
    (evidence/'Kiem_dinh_cap_cu_20261207.json').write_bytes((ROOT/'outputs/lt_soups_paired_statistics_20261207_163334/paired_statistics.json').read_bytes())
    readme='''BÁO CÁO BỔ SUNG SAU XAI — CHỐT 11/12/2026

Mở PDF để đọc/in; mở DOCX để chỉnh sửa. Hai bản cùng nội dung, 29 trang.
Bản gốc xác định mốc là báo cáo tổng hợp ngày 13/11/2026 (nội dung chốt 12/11).
Báo cáo mới chỉ bổ sung công việc sau mốc; kết quả cũ được giữ làm đối chứng.
Nguồn trạng thái HPC chốt 00:36 ngày 11/12/2026, giờ Việt Nam/UTC+7.

Các bảng CSV dùng UTF-8 BOM, mở được bằng Excel. Điểm lưu dưới dạng tỷ lệ
0–1, chưa làm tròn; trong Word/PDF đã đổi sang phần trăm. Chênh lệch trong
báo cáo dùng điểm phần trăm. Độ lệch chuẩn là độ lệch chuẩn mẫu giữa seed.

- Danh_muc_tat_ca_job.csv: đủ 82 job đã xác minh thuộc dự án, kể cả chuẩn bị,
  lỗi, hủy, phục hồi và hold. Có thời gian, exit, tài nguyên, WorkDir/SubmitLine.
- Tat_ca_bien_the_va_nam_chi_so.csv: 61 hàng tổng hợp, gồm các đối chứng được
  dẫn lại; đã kiểm tra cả 5 mean và sample SD từ dự đoán từng seed.
- Chi_tiet_tung_seed_va_ban_du_doan.csv: 173 bản kết quả sau mốc cùng hash.
- Danh_muc_bao_cao_va_nguon.csv: 38 báo cáo/ghi chép, đường dẫn và SHA256.
- Khao_sat_27_nhom_cong_trinh.csv: nguồn, ý tưởng, điều kiện tái lập và trạng
  thái thực sự của từng nhóm bài. Chưa chạy không có nghĩa là accuracy 0%.
- Bang_chung_doi_chieu/: kiểm toán dự đoán, metric/summary gốc được chọn từ
  snapshot HPC, Slurm chỉ thuộc dự án, và phân tích paired bootstrap mới/cũ.
- Kiem_tra_cuoi_cung.json: số lượng đã kiểm, hash của Word/PDF, xác nhận đã
  xem toàn bộ trang xuất bản và báo cáo gốc không bị sửa.

Trong ZIP còn có Tai_lieu_goc/ chứa nguyên bản 38 tài liệu trong danh mục;
Tai_lap_CPU/ chứa dự đoán đã lưu của các so sánh mới, manifest, code bootstrap
và các mảng bootstrap đã tính. Không chứa ảnh dataset hay trọng số mô hình.
Muốn tái lập phân tích CPU: giải nén ZIP, cd Tai_lap_CPU, dùng Python có NumPy,
chạy python analysis/report_after_xai_20261211/paired_report_analysis.py.
Lệnh chỉ phân tích các dự đoán đã lưu, không huấn luyện hoặc gọi GPU/server.
Các khoảng tin cậy là phân tích hậu kiểm trên development test đã được xem;
không thay thế một tập kiểm chứng độc lập hay đo được mọi biến động seed.

Số job, tệp metric, hàng tham chiếu, lần lặp seed và số thí nghiệm huấn luyện
độc lập là các đơn vị đếm khác nhau. Không cộng các bản sao thành kết quả mới.
Báo cáo đã đối chiếu dự đoán với 266 tệp metric GeoGuessr và 12 tệp OSV;
tất cả khớp. Lịch sử chỉ gồm bốn nguồn hội thoại dự án truy cập được.
Việc lập báo cáo không nộp GPU job mới và không thay đổi hàng đợi Slurm.
'''
    (OUT/'DOC_TOI_TRUOC.txt').write_text(readme,encoding='utf-8-sig')

    bundle=OUT/'Tron_bo_bao_cao_va_phu_luc_20261211.zip'
    entries={}
    for path in sorted(OUT.rglob('*')):
        if path.is_file() and path.suffix!='.zip' and path.name!='SHA256_giao_nop.json':
            entries[path.relative_to(OUT).as_posix()]=path
    for item in catalog:
        entries['Tai_lieu_goc/'+item['path']]=ROOT/item['path']
    cpu_files=[ROOT/'geofusion/paired_prediction_statistics.py',HERE/'paired_report_analysis.py',
               HERE/'paired_inputs_index.json',HERE/'new_paired_statistics.json']
    cpu_files += list((HERE/'paired_inputs').rglob('*'))
    cpu_files += list(HERE.glob('*_bootstrap.npz'))
    cpu_files += [ROOT/'artifacts/streetclip_visual_split_20261110'/n for n in
                  ['manifest.csv','labels.json','class_support.csv','summary.json']]
    for path in cpu_files:
        if path.is_file():entries['Tai_lap_CPU/'+path.relative_to(ROOT).as_posix()]=path
    manifest=[{'path_in_zip':name,'bytes':path.stat().st_size,'sha256':sha(path)} for name,path in sorted(entries.items())]
    with zipfile.ZipFile(bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as archive:
        for name,path in sorted(entries.items()):archive.write(path,name)
        archive.writestr('MANIFEST_SHA256.json',json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(bundle) as archive:
        assert archive.testzip() is None
        for item in manifest:
            assert hashlib.sha256(archive.read(item['path_in_zip'])).hexdigest()==item['sha256']
    receipt={'verified_at_utc':datetime.now(timezone.utc).isoformat(),
             'zip_entries_verified':len(manifest)+1,
             'files':[{'path':p.name,'bytes':p.stat().st_size,'sha256':sha(p)} for p in [docx_path,pdf_path,bundle]]}
    save(OUT/'SHA256_giao_nop.json',receipt)
    print(json.dumps({'verification':verification,'bundle':receipt},ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
