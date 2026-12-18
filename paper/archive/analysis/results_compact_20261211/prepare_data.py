"""Prepare typed, audited result records for the compact results workbook."""
import csv,json,statistics
from datetime import datetime
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OLD=ROOT/'analysis/report_after_xai_20261211'
META=json.loads((OLD/'server_metadata.json').read_text(encoding='utf8'))['contents']
SUM=json.loads((OLD/'all_summary_rows.json').read_text(encoding='utf8'))
AUDITS=[]
for name in ['independent_prediction_audit.json','independent_osv_audit.json']:
    AUDITS+=json.loads((OLD/name).read_text(encoding='utf8'))['results']
FIELDS=['top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99']
RUN='/datastore/binhvp/DinhThienPhuc/runs/'
JOBS=json.loads((OLD/'scoped_jobs.json').read_text(encoding='utf8'))
records=[]

def source(path):return META[RUN+path]['data']

def summary(suite,variant,family=None):
    found=[r for r in SUM if r['source']==RUN+suite+'/test_mean_std.csv'
           and r.get('variant',r.get('method'))==variant and (family is None or r.get('family')==family)]
    assert len(found)==1,(suite,variant,family,len(found))
    return found[0]

def add(key,name,suite,variant,job,*,family=None,phase='Sau 13/11',note=''):
    r=summary(suite,variant,family)
    record={'id':key,'name':name,'phase':phase,'seeds':3,'job':job,'note':note,'source':r['source'],
            'variant':variant,'family':family or '',
            'mean':{k:float(r[k+'_mean']) if r.get(k+'_mean') is not None else None for k in FIELDS},
            'sd':{k:float(r[k+'_std']) if r.get(k+'_std') not in (None,'') else None for k in FIELDS}}
    records.append(record)
    return record

def single(key,name,metric,path,job,phase,note):
    flat={k:metric.get(k) for k in FIELDS[:3]}
    flat.update({'macro_f1_'+g:metric['cohorts_by_unique_image_count'][g]['macro_f1_supported'] for g in ['1-19','20-99']})
    result={'id':key,'name':name,'phase':phase,'seeds':1,'job':job,'note':note,'source':path,
            'variant':key,'family':'','mean':flat,'sd':{k:None for k in FIELDS}}
    return result

# Selected milestones from the original 13-Nov report, all on the same 7,504 test.
add('old_ref336','StreetCLIP frozen 336, cosine LA','streetclip_rerank_20261110_191445/rerank','global','12409',phase='Báo cáo 13/11',note='Mốc cùng split mới, không dùng split cũ 7.502 ảnh.')
add('old_frozen672','StreetCLIP frozen 672, cosine LA','streetclip_extensions_20261112_141508/resolution672','cosine_la_tau05','13165',phase='Báo cáo 13/11')
add('old_lora504','StreetCLIP LoRA 504, global','streetclip_extensions_20261112_141508/adapt504','lora','13166',phase='Báo cáo 13/11')
add('old_rerank504','StreetCLIP frozen 504 + rerank','streetclip_rerank_rectangular_20261111_175051/rerank_rectangular','classwise','12718',phase='Báo cáo 13/11')
add('old_lora672','StreetCLIP LoRA 672, global','streetclip_extensions_20261112_141508/adapt_selected','lora','13167',phase='Báo cáo 13/11',note='Mốc tốt nhất của báo cáo 13/11, chưa ghép rerank LoRA.')

# Original reranker result and the independently reproduced release baseline.
add('lora_rerank23357','LoRA 672 + rerank, lần đầu','streetclip_lora_rerank_20261113_185850','lora_classwise_rerank','23357',note='64,32%; khác nguồn với baseline tái lập 64,33%.')
add('baseline','Baseline phát hành, LoRA + rerank','lt_soups_matched_ablations_20261207_164003_full_train','baseline_release_6433','91668 / 91670 / 91672',note='Baseline tái lập ba seed. Các bản sao tham chiếu chỉ giữ một hàng.')
add('baseline_global_release','Baseline tái lập, global trước rerank','lt_soups_matched_ablations_20261207_164003_full_train','baseline_release_global','91668 / 91670 / 91672',note='Global của baseline tái lập, khác nguồn với LoRA global ở báo cáo 13/11.')

# Every new classifier trial, rather than only the successful ones.
for family,label in [('frozen672','Frozen 672'),('lora672','LoRA 672')]:
    for variant in ['linear_ce','linear_la_tau025','linear_la_tau05','linear_la_tau075','linear_la_tau1']:
        add(f'{family}_{variant}',f'{label}, {variant}','streetclip_linear_la_20261113_231849',variant,'26051',family=family)
for key,variant,label in [('linear_la_global','linear_la_global_selected','LoRA, linear LA global được chọn'),('linear_la_rerank','linear_la_classwise_rerank','LoRA, linear LA + rerank')]:
    add(key,label,'streetclip_linear_la_rerank_20261119_194450',variant,'65542',note='Global at-rerank-tau trùng cấu hình được chọn nên không nhân đôi hàng.')
for variant,label in [('extra_e2','Thêm crop E2'),('random4','Bốn crop ngẫu nhiên'),('gradcam4','Bốn crop Grad-CAM'),('finer4','Bốn crop nhỏ'),('uniform_dense','Dense pooling đều'),('xai_dense','Dense pooling theo XAI'),('random_uniform_fusion','Fusion random và uniform'),('finer_xai_fusion','Fusion finer và XAI, val chọn')]:
    note='Nhánh được validation chọn trong đợt XAI.' if variant=='finer_xai_fusion' else 'Điểm test của từng nhánh; không thay kết quả của quy trình chọn bằng validation.'
    add(variant,label,'streetclip_xai_rerank_20261119_200509',variant,'65755',note=note)
for variant,label in [('linear_ce_global','LoRA, linear CE global'),('linear_ce_classwise_rerank','LoRA, linear CE + rerank')]:
    add(variant,label,'streetclip_linear_ce_rerank_20261130_202845',variant,'224941')
for suffix,job,variants in [
    ('fusion','225854',[('crop_gate_mlp_control','Crop gate, đối chứng MLP'),('crop_gate','Crop gate')]),
    ('candidate','225856',[('candidate_gate_mlp_control','Candidate gate, đối chứng MLP'),('candidate_gate','Candidate gate')])]:
    for variant,label in variants:add(variant,label,'streetclip_crop_trials_20261130_215818_'+suffix,variant,job)
for variant,label in [('original_crops_retrained','Crop gốc, học lại head'),('clahe_crops','Crop CLAHE')]:
    add(variant,label,'streetclip_clahe_recovery_20261201_112323',variant,'225858 / 234058',note='Lần đầu lỗi quota; phục hồi hoàn tất cả ba seed.')
for variant,label in [('ltsoups_global','LT-Soups K-Means, global τ1'),('ltsoups_rerank','LT-Soups K-Means τ1 + rerank')]:
    add('km_'+variant,label,'lt_soups_geolocation_20261201_171212',variant,'237631')
for variant,label in [('classifier_tau05_global','K-Means, học lại classifier τ0,5'),('classifier_tau05_fixed_rerank','K-Means, classifier mới + rerank cũ')]:
    add(variant,label,'lt_soups_classifier_tau05_20261203_140354',variant,'254390')
add('kmeans_final','K-Means, classifier và rerank học lại','lt_soups_tau05_reranker_20261203_155325','classifier_tau05_retrained_rerank','254421')
add('full_global','Toàn train + EMA, global sau học lại head','lt_soups_matched_ablations_20261207_164003_full_train','ltsoups_global','308696 / 322256')
add('full_final','Toàn train + EMA + học lại head/rerank','lt_soups_matched_ablations_20261207_164003_full_train','ltsoups_rerank','308696 / 322256',note='Một LoRA mỗi seed, không gộp nhiều mô hình. Cao nhất về mean ba seed trên test này.')

main_three_count=len(records)
for key,label,path,job,note in [
 ('pilot_base','Baseline tái huấn luyện seed 406','consistency_pilot_20261208_155340/baseline/test/metrics.json','322883','Đối chứng riêng cho consistency. Top-5 lệch một ảnh so baseline phát hành.'),
 ('pilot_cr','Baseline + consistency seed 406','consistency_pilot_20261208_155340/consistency/test/metrics.json','322883','Một seed. Đối chiếu baseline cùng job, không có cải thiện trong pilot.'),
 ('release406','Baseline phát hành seed 406','geobench_20261121_143145/ours/seed_406/test/metrics.json','91668','Đối chứng đọc từ kết quả cũ cho cue pilot.'),
 ('pilot_cue','Baseline + nhiệm vụ cue seed 406','geographic_cue_pilot_20261210_review_v2/geographic_cues/test/metrics.json','352287','Một seed. 13/26 cue được dùng; tăng nhẹ tổng thể nhưng F1 cực hiếm giảm.')]:
    records.append(single(key,label,source(path),RUN+path,job,'Pilot seed 406',note))

# Independent pipelines on the same test, with distinct supervision/protocol.
benchmark=[]
for key,label,path,job,note in [
 ('qwen4','Qwen3-VL-4B','geobench_vlm_20261121_143652/qwen4/metrics.json','91730','Zero-shot trên dataset. Prompt 124 nhãn, xếp Top-5.'),
 ('qwen8','Qwen3-VL-8B','geobench_vlm_20261121_143652/qwen8/metrics.json','91734','Zero-shot trên dataset. Prompt 124 nhãn, xếp Top-5.'),
 ('llava','LLaVA-NeXT Mistral-7B','geobench_vlm_20261121_143652/llava_mistral/metrics.json','91738','Zero-shot trên dataset. Điểm thuộc cấu hình thực chạy.'),
 ('zs','StreetCLIP text zero-shot','streetclip_zeroshot_short_20261207_220538/test/metrics.json','311897','So ảnh với văn bản của 124 nhãn, không học nhãn GeoGuessr.'),
 ('gr_old','GeoReasoner native, parser strict cũ','geopaper_native_20261125_220909/georeasoner/native/metrics.json','154654','Sinh một quốc gia. Top-5 không áp dụng.'),
 ('gr_new','GeoReasoner native, adapter/template sửa','geopaper_native_20261126_145819/georeasoner/native/metrics.json','162968','Hai adapter ghép và template đã sửa. Top-5 không áp dụng. Không xác nhận ghép adapter bởi tác giả.'),
 ('gr_ll_old','GeoReasoner likelihood124, recipe cũ','geopaper_native_20261125_220909/georeasoner/likelihood124/metrics.json','154654','Ranking 124 nhãn theo sum logprob là phần mở rộng của nhóm.'),
 ('gr_ll_new','GeoReasoner likelihood124, recipe sửa','geopaper_native_20261126_145819/georeasoner/likelihood124/metrics.json','162968','Ranking 124 nhãn theo sum logprob. Khác native reasoning.')]:
    record=single(key,label,source(path),RUN+path,job,'Benchmark GeoGuessr',note)
    record.update({'dataset':'GeoGuessr 7.504 test','samples':7504})
    benchmark.append(record)
parsed=json.loads((ROOT/'analysis/georeasoner_audit_20261126/parser_reanalysis.json').read_text(encoding='utf8'))['recovered_metrics']
record=single('gr_parsed','GeoReasoner cũ, parse lại cùng output',parsed,'analysis/georeasoner_audit_20261126/parser_reanalysis.json','154654','Benchmark GeoGuessr','Chỉ parse lại output đã có. Không phải chạy model mới. Top-5 không áp dụng.')
record.update({'dataset':'GeoGuessr 7.504 test','samples':7504});benchmark.append(record)

osv=[]
for key,label,suite,variant,job,dataset,samples in [
 ('osv_ext_global','GeoGuessr-trained, global','external_osv5m_eval_repaired_20261119_214913','external_global','66808','OSV external 167.048',167048),
 ('osv_ext_rerank','GeoGuessr-trained + rerank','external_osv5m_eval_repaired_20261119_214913','external_rerank','66808','OSV external 167.048',167048),
 ('osv_native_global','OSV-only, global','osv_native_repair_20261120_212429','global','81245','OSV-only test 10.000',10000),
 ('osv_native_rerank','OSV-only + rerank','osv_native_repair_20261120_212429','rerank','81245','OSV-only test 10.000',10000)]:
    r=summary(suite,variant)
    row={'id':key,'name':label,'phase':'OSV','seeds':3,'job':job,'source':r['source'],'variant':variant,
         'family':'','dataset':dataset,'samples':samples,'note':'Nhóm tần suất lớp theo GeoGuessr gốc.' if samples==167048 else 'Train từ pretrained gốc trên OSV 100k/10k/10k. Không khởi tạo GeoGuessr checkpoint.',
         'mean':{k:float(r[k+'_mean']) for k in FIELDS},'sd':{k:float(r[k+'_std']) if r.get(k+'_std') else None for k in FIELDS}}
    osv.append(row)

assert len({r['id'] for r in records})==len(records)
best=max(records[:main_three_count],key=lambda r:r['mean']['macro_f1_supported'])
assert best['id']=='full_final'
single_best=max([a for a in AUDITS if a['samples']==7504],key=lambda a:a['recomputed']['macro_f1_supported'])
assert '/uniform_dense/' in single_best['path'] and '/seed_406/' in single_best['path']

# Verify the selected historical summary means/SDs from already audited seed files.
verification=[]
for r in records[:5]:
    root=r['source'].rsplit('/',1)[0]+'/'
    candidates=[a for a in AUDITS if a['path'].startswith(root) and r['variant'] in a['path'][len(root):].split('/')]
    assert len(candidates)==3,(r['id'],[a['path'] for a in candidates])
    for k in FIELDS:
        vals=[a['recomputed'][k] for a in candidates]
        assert abs(statistics.mean(vals)-r['mean'][k])<1e-12
        if r['sd'][k] is not None:assert abs(statistics.stdev(vals)-r['sd'][k])<1e-12
    verification.append({'id':r['id'],'audited_seed_paths':[a['path'] for a in candidates]})

payload={'fields':FIELDS,'geo':records,'three_seed_rows':main_three_count,'benchmark':benchmark,'osv':osv,
         'seed_records':AUDITS,'jobs':JOBS,'fresh_check':json.loads((HERE/'fresh_server_check.json').read_text(encoding='utf8')),
         'best_three_seed_id':best['id'],'best_single_seed':single_best,
         'old_milestones_verified':verification,
         'summary_ids':['full_final','xai_dense','uniform_dense','extra_e2','kmeans_final','clahe_crops','baseline','lora_rerank23357','linear_la_rerank','old_lora672','old_rerank504','old_lora504','old_frozen672','old_ref336']}
(HERE/'workbook_data.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps({'geo_rows':len(records),'three_seed_rows':main_three_count,'benchmark_rows':len(benchmark),'osv_rows':len(osv),'audited_seed_files':len(AUDITS),'best_mean_macro_f1':best['mean']['macro_f1_supported'],'best_single_macro_f1':single_best['recomputed']['macro_f1_supported']}))
