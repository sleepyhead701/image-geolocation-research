"""Evidence-backed content model shared by the report and its figures."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'output/nckh_bo_sung_sau_XAI_20261211'
RUNROOT='/datastore/binhvp/DinhThienPhuc/runs/'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))


META=read(HERE/'server_metadata.json')['contents']
SUMMARIES=read(HERE/'all_summary_rows.json')
FIELDS=['top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99']
HEADERS=['Hệ thống / cấu hình','Top-1','Top-5','Macro-F1','F1 1–19','F1 20–99']


def source(relative):return META[RUNROOT+relative]['data']


def summary(suite,variant,family=None):
    found=[r for r in SUMMARIES if r['source']==RUNROOT+suite+'/test_mean_std.csv'
           and r['variant']==variant and (family is None or r.get('family')==family)]
    assert len(found)==1,(suite,variant,family,len(found))
    return found[0]


def number(value,digits=2):return f'{value:.{digits}f}'.replace('.',',')


def percent(value,digits=2):return 'N/A' if value is None else number(100*float(value),digits)


def row_summary(name,row,sd=True):
    return [name]+[percent(row.get(k+'_mean')) + (' ± '+percent(row[k+'_std']) if sd and k+'_std' in row else '') for k in FIELDS]


def flat(metric):
    return {**{k:metric.get(k) for k in FIELDS[:3]},
      **{'macro_f1_'+g:metric['cohorts_by_unique_image_count'][g]['macro_f1_supported'] for g in ['1-19','20-99']}}


def row_metric(name,metric):
    m=flat(metric)
    return [name]+[percent(m[k]) for k in FIELDS]


BASE=summary('lt_soups_matched_ablations_20261207_164003_full_train','baseline_release_6433')
FULL=summary('lt_soups_matched_ablations_20261207_164003_full_train','ltsoups_rerank')
KMEANS=summary('lt_soups_tau05_reranker_20261203_155325','classifier_tau05_retrained_rerank')
CUE=source('geographic_cue_pilot_20261210_review_v2/comparison.json')
CONSISTENCY=source('consistency_pilot_20261208_155340/comparison.json')
NEW_STATS=read(HERE/'new_paired_statistics.json')
OLD_STATS=read(ROOT/'outputs/lt_soups_paired_statistics_20261207_163334/paired_statistics.json')
assert abs(100*(float(FULL['macro_f1_supported_mean'])-float(BASE['macro_f1_supported_mean']))-
           NEW_STATS['comparisons']['full_train_vs_release']['metrics']['macro_f1_supported']['observed_delta_pp'])<1e-10


def ci_text(values):return '['+number(values[0])+'; '+number(values[1])+']'


def normalized_content():
    blocks=[]
    def add(kind,**data):blocks.append({'kind':kind,**data})
    def p(text,source_id=None):add('p',text=text,source_id=source_id)
    def h(text,level=1):add('heading',text=text,level=level)
    def table(title,headers,rows,source_id=None,widths=None):add('table',title=title,headers=headers,rows=rows,source_id=source_id,widths=widths)
    def figure(filename,caption):add('figure',filename=filename,caption=caption)
    def bullet(text):add('bullet',text=text)
    def equation(text):add('equation',text=text)

    add('title',text='Báo cáo tiến độ nghiên cứu')
    add('subtitle',text='Phân loại quốc gia từ ảnh đường phố\nCập nhật sau báo cáo có XAI ngày 13/11/2026')
    p('Ngày tổng hợp: 11/12/2026. Phạm vi dữ liệu đối chiếu trên server được chốt lúc 00:36 ngày 11/12/2026, giờ Việt Nam/UTC+7. Bản báo cáo này bổ sung những công việc sau báo cáo tổng hợp ngày 13/11; các kết quả trước mốc chỉ được nhắc để làm đối chứng.')
    p('Kết quả nổi bật mới nhất là đối chứng một LoRA học trên toàn bộ train, có EMA, huấn luyện lại classifier và reranker: '+percent(FULL['macro_f1_supported_mean'])+' ± '+percent(FULL['macro_f1_supported_std'])+'% Macro-F1 qua ba seed. Cấu hình này cao hơn baseline phát hành '+number(100*(float(FULL['macro_f1_supported_mean'])-float(BASE['macro_f1_supported_mean'])))+' điểm phần trăm. Đây là mức trung bình cao nhất quan sát trong các cấu hình ba seed đã hoàn tất được tổng hợp ở báo cáo; chưa phải một kết luận vượt trội trên tập kiểm chứng độc lập.', 'E02–E04, E16')
    table('Bảng 1. Các mốc cần nắm trước khi đọc chi tiết',
      ['Mốc / nhánh','Số seed','Macro-F1 (%)','Ý nghĩa'],[
       ['Mốc báo cáo 13/11: LoRA 672 global','3','62,09 ± 0,26','Encoder đã thích nghi, chưa ghép rerank LoRA mới'],
       ['Baseline phát hành, tái lập 21–23/11','3',percent(BASE['macro_f1_supported_mean'])+' ± '+percent(BASE['macro_f1_supported_std']),'Mốc so sánh chính của các thử nghiệm sau'],
       ['LT-Soups K-Means, classifier 0,5 và reranker học lại','3',percent(KMEANS['macro_f1_supported_mean'])+' ± '+percent(KMEANS['macro_f1_supported_std']),'Tăng nhỏ; khoảng tin cậy chênh lệch còn chứa 0'],
       ['Một LoRA toàn train, EMA và học lại head','3',percent(FULL['macro_f1_supported_mean'])+' ± '+percent(FULL['macro_f1_supported_std']),'Đối chứng mới; không gộp nhiều mô hình'],
       ['Consistency regularization','1',percent(CONSISTENCY['consistency']['macro_f1_supported']),'Không cải thiện so với baseline cùng seed'],
       ['Thêm nhiệm vụ dấu hiệu địa lý','1',percent(CUE['candidate']['macro_f1_supported']),'Pilot tăng nhẹ; nhóm cực hiếm giảm']], 'E01, E03–E04, E15–E18', [2.55,.45,1.0,2.5])
    p('Các kết quả mới không cộng dồn với nhau. XAI, CLAHE, fusion, LT-Soups, consistency và cue supervision là các nhánh thử nghiệm riêng trừ khi báo cáo nói rõ chúng được kết hợp. Checkpoint đang phát hành trên GitHub vẫn là bản baseline khoảng 64,33% Macro-F1; báo cáo không tự thay phiên bản phát hành bằng cấu hình mới.')

    h('1. Mốc bắt đầu và cách đối chiếu lịch sử')
    p('Bản gốc được dùng là output/nckh_tong_hop_20261113/Bao_cao_NCKH_cap_nhat_20261113.docx. Nội dung bản này chốt các thí nghiệm đến ngày 12/11: prototype, Qwen trên split cũ, audit ảnh gần trùng, hình học đầu vào, crop/rerank frozen và LoRA 672. Báo cáo đã có XAI cho checkpoint trước, nhưng phần “việc tiếp theo” còn đề xuất ghép LoRA với rerank và đưa XAI vào chọn vùng. Các việc đó được triển khai ở giai đoạn mới.', 'E01')
    p('Đối chiếu sử dụng bốn lớp bằng chứng: nội dung các báo cáo cũ; source/config và biên nhận triển khai; Slurm accounting cùng log và marker trên HPC; lịch sử hội thoại dự án tìm qua chỉ mục Orca/Codex. Bốn tệp lịch sử truy cập được có 664 tin nhắn user/assistant sau mốc lọc. Lịch sử chat giúp xác định mục đích và lần thay thế job; số điểm được ưu tiên lấy từ dự đoán, metric và manifest, thay vì lấy một phát biểu cũ làm số liệu cuối.', 'E02–E04, E21')
    coverage=read(HERE/'report_coverage.json')
    p('Danh mục cuối có '+str(coverage['job_count'])+' job sau mốc: 33 COMPLETED, 41 CANCELLED, 6 FAILED, 1 OUT_OF_MEMORY và 1 PENDING đang hold. Các job tải trọng số, chuẩn bị dữ liệu và tổng hợp cũng được ghi riêng. Không coi một job COMPLETED là bằng chứng đã hoàn thành toàn bộ benchmark nếu nó chỉ chuẩn bị môi trường. Các job của dự án khác trong tài khoản dùng chung đã được loại khỏi danh mục.', 'E02')
    p('Trong lần tổng hợp này, nhóm tính lại 266 bộ metric GeoGuessr trên 7.504 ảnh và 12 bộ metric OSV từ dự đoán có sẵn; tất cả khớp số đã lưu. Số tệp metric không phải số mô hình huấn luyện độc lập: một số là bản sao đối chứng, nhiều tệp thuộc các seed hoặc các cách rerank cùng backbone. Danh mục đi kèm giữ cả nguồn tệp và SHA256 để truy vết nhưng không cộng các bản sao thành thí nghiệm mới.', 'E03')
    p('Báo cáo có 38 báo cáo/tài liệu ghi chép trong danh mục nguồn, gồm cả bản cũ và các bản trùng nội dung cần nhận diện. Phụ lục có đủ 82 job; các CSV kèm theo chứa 61 hàng tổng hợp sau mốc, kể cả các hàng đối chứng được dẫn lại, và 173 bản kết quả theo seed/track sau mốc. Việc lập báo cáo không nộp thêm job GPU.', 'E02–E04, E21')

    h('2. Dữ liệu, metric và pipeline đối chứng')
    p('Các thí nghiệm GeoGuessr mới giữ nguyên split đã gom ảnh gần trùng: 34.997 train, 7.495 validation và 7.504 test, tổng 49.996 ảnh duy nhất. Mô hình có 124 đầu ra; test có 111 nhãn có ground truth. Manifest SHA256 bắt đầu ec450201953174f9 và được ghi đầy đủ trong phụ lục bằng chứng. Không trộn các số trên split cũ 7.502 ảnh test với bảng mới.', 'E01, E03')
    table('Bảng 2. Các nhóm đánh giá trên GeoGuessr', ['Số ảnh duy nhất/lớp trong toàn dataset','Nhãn có test','Ảnh test'],[
       ['1–19','24','36'],['20–99','31','269'],['100–499','33','1.040'],['500+','23','6.159']], 'E01, E03',[3.6,1.2,1.7])
    p('Macro-F1 lấy trung bình F1 trên 111 nhãn có ảnh test; dự đoán vẫn cạnh tranh trên đủ 124 nhãn. F1 theo nhóm được tính từ ma trận nhầm lẫn đầy đủ, bao gồm false positive đến từ các nhóm khác. Các nhóm trên được xác định bằng số ảnh duy nhất mỗi lớp của GeoGuessr gốc, không phải số ảnh trong riêng test. Một ảnh tương đương 2,78 điểm accuracy ở nhóm 1–19, nên biến động ở nhóm này cần được đọc cùng cỡ mẫu.')
    p('Các chỉ số trong bảng có đơn vị %. Với ba seed 406/407/408, báo cáo dùng mean ± độ lệch chuẩn mẫu. Các seed dùng cùng split, không phải ba cách chia dữ liệu độc lập. Biến động giữa seed khác với bất định do lấy mẫu ảnh/địa điểm. Pilot một seed không được coi là trung bình ba seed.')
    p('Pipeline baseline sau khi hoàn thiện gồm: che giao diện; tạo một ảnh global 672 × 294 và bốn crop 336 × 336; trích đặc trưng StreetCLIP; fine-tune LoRA trên Q/V hai vision block cuối với rank 8, alpha 16; học classifier cosine với logit adjustment τ = 0,5; sau đó dùng local classifier để xếp lại đúng năm ứng viên của global. Rerank giữ nguyên tập Top-5, nên nó có thể đổi Top-1 và Macro-F1 nhưng không tự bổ sung nhãn thật đang nằm ngoài Top-5.', 'E06, E10')
    equation('Loss phân loại: CE(s(x) + τ log π_train, y). Khi suy luận dùng điểm s(x) gốc.')
    equation('Điểm rerank trong tập ứng viên global Top-5: s_global(k) + λ · s_local(k).')
    p('Warm-up head dùng 100 epoch; LoRA dùng 6 epoch, microbatch 8, effective batch 32, learning rate head/LoRA 10⁻⁴. Local head học 60 epoch trên embedding đã cố định. Checkpoint và λ được chọn trên validation; λ thuộc {0; 0,125; 0,25; 0,5; 0,75; 1; 1,5}. Không dùng ground truth của test để tạo hoặc bổ sung danh sách ứng viên hay prompt.', 'E06, E10')
    figure('pipeline.png','Hình 1. Pipeline đối chứng. Các nhánh cải tiến được so riêng với pipeline này; XAI và cue supervision không mặc nhiên là thành phần của checkpoint phát hành.')

    h('3. XAI sau báo cáo cũ và kết hợp LoRA với rerank')
    h('3.1. Giải thích đúng checkpoint LoRA bằng occlusion và Grad-CAM',2)
    p('Job 16968 và 20182 đã hoàn tất ngày 13/11, lần lượt 52 và 53 giây. Hai phép giải thích dùng đúng checkpoint LoRA 672 seed 407, epoch 6; seed được chọn bằng validation. Có 16 ảnh minh họa, trong đó 12 ảnh chọn phân tầng và 4 ảnh chọn theo kết quả để minh họa ca sửa đúng/đổi sai. Bốn ảnh bổ sung không tham gia thống kê trung bình.', 'E05')
    p('Đã xuất đủ PNG, CAM thô NPZ và evidence JSON; kiểm tra gradient patch khác 0, bản đồ hữu hạn, lưới CAM 21 × 48 và bỏ padding đúng hình học. Forward dùng attribution khớp logits inference trên các ảnh kiểm tra; trọng số không thay đổi. Grad-CAM chuẩn xét logit nhãn dự đoán, contrastive xét chênh Top-1 trừ Top-2; occlusion đo thay đổi chênh này khi che các ô 4 × 6.', 'E05')
    table('Bảng 3. Che đồng thời ba vùng trên 12 ảnh chọn phân tầng', ['Cách chọn vùng','Mức giảm chênh logit trung bình'],[
       ['Grad-CAM contrastive','0,375'],['Occlusion','1,689'],['Ngẫu nhiên, 16 lượt/ảnh','−0,012']], 'E05',[3.8,2.7])
    p('Grad-CAM contrastive cho mức giảm dương ở 5/12 ảnh và hơn đối chứng ngẫu nhiên trung bình ở 6/12 ảnh; trung vị mức giảm khoảng −0,076. Vì vậy, các vùng sáng chưa chứng minh khả năng chọn bằng chứng ổn định. Occlusion có lợi thế vì cách chọn và cách đánh giá cùng dựa trên che vùng. Các ví dụ này giải thích hành vi của checkpoint có sẵn, không phải một lần tăng accuracy hoặc Macro-F1.', 'E05')
    figure('xai_example.png','Hình 2. Ví dụ Slovenia từ artifact Grad-CAM/occlusion thật. Frozen đoán Slovakia, LoRA sửa thành Slovenia. Heatmap biểu diễn độ nhạy của mô hình; không được diễn giải thành nhãn vật thể địa lý đã được kiểm chứng.')
    h('3.2. LoRA 672 kết hợp classwise rerank',2)
    suite='streetclip_lora_rerank_20261113_185850'
    table('Bảng 4. Job 23357, đủ ba seed',HEADERS,[
      row_summary('LoRA global',summary(suite,'lora_global')),
      row_summary('LoRA + classwise rerank',summary(suite,'lora_classwise_rerank'))], 'E04, E06')
    p('Job 23357 đã trích lại cả global và crop bằng encoder LoRA tương ứng từng seed, không dùng nhầm cache crop của encoder frozen. So với LoRA global, classwise rerank tăng khoảng 2,23 điểm Macro-F1, 3,58 điểm F1 nhóm 1–19 và 3,68 điểm F1 nhóm 20–99. Đây là bước hoàn thành trực tiếp một đề xuất còn mở trong báo cáo ngày 13/11.', 'E06')
    p('Sau đó các job 91668, 91670 và 91672 tái lập pipeline từ đầu cho ba seed trong đợt benchmark. Kết quả mới là 87,08 ± 0,06% Top-1; 97,88 ± 0,04% Top-5; 64,33 ± 0,39% Macro-F1; 41,21 ± 1,60% và 61,33 ± 1,05% F1 hai nhóm ít ảnh. Mốc 64,32% của job 23357 và 64,33% của bản tái lập có provenance riêng; chênh rất nhỏ không được gán cho một thay đổi thuật toán chưa kiểm chứng.', 'E03, E06, E10')

    h('4. Thay classifier, crop và cách kết hợp đặc trưng')
    h('4.1. Linear CE và logit adjustment',2)
    suite='streetclip_linear_la_20261113_231849'
    for family,title in [('frozen672','backbone frozen 672'),('lora672','backbone LoRA 672')]:
        table('Bảng 5'+('a' if family=='frozen672' else 'b')+'. Job 26051, '+title,HEADERS,
          [row_summary(v,summary(suite,v,family)) for v in ['linear_ce','linear_la_tau025','linear_la_tau05','linear_la_tau075','linear_la_tau1']], 'E04')
    p('Linear CE đạt Top-1 cao nhưng Macro-F1 và F1 lớp hiếm thấp hơn các cấu hình LA phù hợp. Với LoRA, τ = 0,5 cho Macro-F1 63,47% trong lưới đã thử, còn τ quá lớn làm giảm Top-1 và Macro-F1. Không chọn τ bằng test; thứ hạng trên test ở bảng là kết quả quan sát để phân tích, khác với cấu hình được validation chọn.', 'E04')
    suite='streetclip_linear_la_rerank_20261119_194450'
    table('Bảng 6. Job 65542, linear LA và rerank',HEADERS,[
      row_summary('Global chọn bằng validation',summary(suite,'linear_la_global_selected')),
      row_summary('Global tại tau của rerank',summary(suite,'linear_la_global_at_rerank_tau')),
      row_summary('Linear LA + classwise rerank',summary(suite,'linear_la_classwise_rerank')),
      row_summary('Đối chứng cosine LA + rerank cũ',summary(suite,'prior_cosine_la_classwise_rerank'))], 'E04')
    p('Linear LA + rerank đạt Top-1 87,80% nhưng Macro-F1 63,56%, thấp hơn cosine LA + rerank khoảng 64,32%. Hai hàng global ở bảng này bằng nhau vì lựa chọn tau trùng nhau; không được tính thành hai lượt huấn luyện mới.', 'E04')
    suite='streetclip_linear_ce_rerank_20261130_202845'
    table('Bảng 7. Job 224941, linear CE kết hợp rerank',HEADERS,[
      row_summary('Linear CE global',summary(suite,'linear_ce_global')),
      row_summary('Linear CE + classwise rerank',summary(suite,'linear_ce_classwise_rerank')),
      row_summary('Đối chứng cosine LA + rerank',summary(suite,'prior_cosine_la_classwise_rerank')),
      row_summary('Đối chứng linear LA + rerank',summary(suite,'prior_linear_la_classwise_rerank'))], 'E04, E13')
    p('Linear CE có Top-5 khoảng 98,27%, cao hơn cosine LA, nhưng F1 nhóm cực hiếm chỉ khoảng 22%. Sau rerank, Macro-F1 tăng từ 59,40 lên 60,28% mà vẫn thấp hơn baseline cân bằng. Điều này cho thấy độ phủ Top-5 cao là điều kiện hữu ích nhưng chưa đủ để giải quyết lựa chọn cuối và false positive ở lớp hiếm.', 'E04, E13')

    h('4.2. XAI thực sự tham gia chọn vùng và pooling',2)
    suite='streetclip_xai_rerank_20261119_200509'
    table('Bảng 8. Job 65755, mọi nhánh đã hoàn tất qua ba seed',HEADERS,[
      row_summary(v,summary(suite,v)) for v in ['reference_6432','extra_e2','random4','gradcam4','finer4','uniform_dense','xai_dense','random_uniform_fusion','finer_xai_fusion']], 'E04, E07')
    p('Các đối chứng gồm bốn crop ngẫu nhiên, crop theo Grad-CAM, crop nhỏ hơn, dense pooling đều và dense pooling có trọng số XAI, cùng các cách ghép đặc trưng. Mục đích là tách lợi ích của thêm quan sát cục bộ khỏi lợi ích riêng của cách chọn vùng bằng XAI. Tập Top-5 global giữ nguyên.', 'E07')
    p('xai_dense đạt 64,93% Macro-F1 trên test nhưng uniform_dense đã đạt 64,92%, chênh chỉ khoảng 0,01 điểm. Hơn nữa, nhánh được chọn bằng validation là finer_xai_fusion, đạt khoảng 64,09% trên test. Vì vậy, chưa có bằng chứng rằng lựa chọn vùng bằng XAI tạo ra cải thiện riêng rõ ràng; không dùng riêng hàng test cao nhất như kết quả của một quy trình đã được validation chọn.', 'E07')

    h('4.3. Fusion gate và CLAHE',2)
    table('Bảng 9. Các gate có đối chứng MLP cùng thiết kế',HEADERS,[
      row_summary('Baseline phát hành',BASE),
      row_summary('Crop gate: MLP control',summary('streetclip_crop_trials_20261130_215818_fusion','crop_gate_mlp_control')),
      row_summary('Crop gate',summary('streetclip_crop_trials_20261130_215818_fusion','crop_gate')),
      row_summary('Candidate gate: MLP control',summary('streetclip_crop_trials_20261130_215818_candidate','candidate_gate_mlp_control')),
      row_summary('Candidate gate',summary('streetclip_crop_trials_20261130_215818_candidate','candidate_gate'))], 'E04, E13')
    p('Job 225854 học trọng số kết hợp các crop; 225856 bổ sung thông tin ứng viên. Các MLP control được dùng để kiểm soát thay đổi capacity/kiến trúc đầu phân loại. Hai gate đạt khoảng 63,81 và 63,80% Macro-F1, thấp hơn baseline 64,33%; đối chứng MLP gần baseline hơn. Các thiết kế gate đã thử chưa chứng minh lợi ích.', 'E13')
    table('Bảng 10. CLAHE: lần chạy đầu và phục hồi hoàn tất',HEADERS,[
      row_summary('Baseline phát hành',BASE),
      row_summary('Crop gốc, huấn luyện lại local head',summary('streetclip_clahe_recovery_20261201_112323','original_crops_retrained')),
      row_summary('Crop CLAHE',summary('streetclip_clahe_recovery_20261201_112323','clahe_crops'))], 'E04, E13')
    p('CLAHE chuyển crop sang Lab, xử lý kênh sáng L và trộn 50% kênh gốc với 50% kênh đã tăng tương phản, giữ hai kênh màu. Job 225858 thất bại do quota ghi dữ liệu; sau xử lý cache tải tạm, job 234058 tái sử dụng cache hợp lệ và hoàn tất đủ ba seed. Bản crop gốc huấn luyện lại tái tạo baseline; CLAHE tăng khoảng 0,17 điểm Macro-F1 nhưng F1 nhóm 1–19 giảm khoảng 0,32 điểm. Chưa có kiểm định riêng chứng minh mức tăng nhỏ này ổn định.', 'E13')

    h('5. Benchmark mô hình khác trên cùng test GeoGuessr')
    h('5.1. Qwen, LLaVA và StreetCLIP text zero-shot',2)
    rows=[row_summary('Pipeline của nhóm, supervised, n = 3',BASE)]
    for model,label in [('qwen4','Qwen3-VL-4B, zero-shot trên dataset'),('qwen8','Qwen3-VL-8B, zero-shot trên dataset'),('llava_mistral','LLaVA-NeXT Mistral-7B, zero-shot')]:
        rows.append(row_metric(label,source('geobench_vlm_20261121_143652/'+model+'/metrics.json')))
    rows.append(row_metric('StreetCLIP text zero-shot',source('streetclip_zeroshot_short_20261207_220538/test/metrics.json')))
    table('Bảng 11. Benchmark cùng 7.504 ảnh, khác chế độ giám sát',HEADERS,rows,'E03, E10–E11, E19')
    p('Qwen4, Qwen8 và LLaVA-Mistral hoàn tất đủ test ở các job 91730, 91734 và 91738. Prompt yêu cầu xếp năm nhãn trong danh sách 124 tên quốc gia/vùng lãnh thổ; ảnh được che giao diện, dtype float16, tối đa 128 token. Qwen sử dụng cap 802.816 pixel. Qwen2B ở job 91726 bị hủy sau 414 ảnh, và job tiếp tục 94874 bị hủy trước chạy; không có điểm full-test cho model này.', 'E02, E10–E11')
    p('Audit đã đối chiếu parser của benchmark tham khảo; áp lại parser không đổi năm chỉ số của các hàng đã chấm. Tuy nhiên, native processor trên một ảnh validation rộng tạo khoảng 1.032.192 pixel, khác cap của run. Repo tham khảo không cung cấp đủ inference/environment để xác minh mọi setting. Run cũ không lưu đầy đủ generated token IDs nên độ dài retokenize không chứng minh thời điểm EOS. LLaVA có dự đoán tập trung vào ít quốc gia; điểm thấp chưa đủ để khái quát năng lực của mọi thiết lập LLaVA.', 'E11')
    p('StreetCLIP text zero-shot được chạy riêng ở job 311897, hoàn tất 08/12 trong 8 phút 45 giây. Nó không học nhãn train của nhóm; so ảnh với mô tả văn bản của 124 nhãn. Đây là baseline zero-shot thực sự, khác các classifier đã được supervised train trên embedding StreetCLIP. Các hàng Qwen cũ trên split 7.502 ảnh thuộc báo cáo trước không được trộn vào bảng này.', 'E02–E03, E19')
    p('So sánh này cho biết hiệu quả các hệ thống trong protocol đã thực thi. Pipeline của nhóm đã học GeoGuessr train, trong khi các VLM trong bảng chưa fine-tune trên train đó. Cùng test không đồng nghĩa cùng supervision, pretraining, compute hoặc khớp hoàn toàn setting paper; báo cáo không dùng bảng này để tuyên bố state of the art.', 'E10–E11')
    figure('benchmark.png','Hình 3. Macro-F1 trên cùng GeoGuessr test. Nhãn chỉ rõ mức giám sát; không diễn giải biểu đồ như đối chứng cùng chế độ huấn luyện.')

    h('5.2. GeoReasoner: hai track, nhiều lần sửa và kiểm chứng',2)
    p('GeoReasoner dùng Qwen-VL-Chat với adapter reasoning/location, không phải Qwen3-VL. Job 137434 thất bại ở lần triển khai đầu; 154654 hoàn tất recipe cũ. Audit sau đó phát hiện vấn đề namespace/hoạt động của adapter và khác biệt template. Job 162965 được hủy để căn chỉnh; 162968 chạy bản reconstruction paper_stacked_named với template checkpoint, kiểm tra tensor adapter và parser field-prefix. Lịch sử các bản cũ được giữ riêng.', 'E02, E12')
    old=source('geopaper_native_20261125_220909/georeasoner/native/metrics.json')
    parsed=read(ROOT/'analysis/georeasoner_audit_20261126/parser_reanalysis.json')['recovered_metrics']
    new=source('geopaper_native_20261126_145819/georeasoner/native/metrics.json')
    table('Bảng 12. Native: một câu trả lời quốc gia, Top-5 không được cung cấp',HEADERS,[
      row_metric('154654, parser strict ban đầu',old),row_metric('154654, cùng output, parser field-prefix',parsed),
      row_metric('162968, sửa adapter/template và parser',new)], 'E03, E12')
    p('Sửa parser trên cùng dự đoán cũ nâng Top-1 từ 48,27 lên 51,24%, nên không được coi mức tăng đó là cải thiện của model. So hai run với cùng parser, bản sửa adapter/template đạt 60,37% Top-1 và 27,42% Macro-F1. Output không ánh xạ được giảm từ 1.520 ở run cũ đã reparsed xuống 25. Hai sửa đổi adapter/template thực hiện cùng nhau nên chưa tách được đóng góp riêng. Bản reconstruction chưa được tác giả xác nhận độc lập.', 'E12')
    table('Bảng 13. Likelihood124: phần mở rộng riêng của nhóm',HEADERS,[
      row_metric('154654, likelihood124',source('geopaper_native_20261125_220909/georeasoner/likelihood124/metrics.json')),
      row_metric('162968, likelihood124',source('geopaper_native_20261126_145819/georeasoner/likelihood124/metrics.json'))], 'E03, E12')
    p('Track likelihood124 chấm tổng log-probability tên đầy đủ của từng nhãn và end-of-turn, sau đó xếp hạng 124 ứng viên. Đây là mở rộng của nhóm để có Top-5, không phải Top-5 nguyên bản của GeoReasoner. Native chỉ cung cấp một quốc gia nên Top-5 phải để N/A. Không lấy các tên quốc gia nhắc trong phần lý do để tự tạo thêm dự đoán.', 'E12')
    p('Trạng thái cũ ngày 27/11 mới quan sát ranking dở; lần đối chiếu hiện tại xác nhận 162968 đã COMPLETED sau 26 giờ 28 phút 17 giây và cả hai track đủ 7.504 ảnh. Ranking bản sửa đạt 60,83% Top-1; 86,77% Top-5; 32,76% Macro-F1. Đây là cập nhật trạng thái có bằng chứng mới, thay cho ghi chú đang chạy trong tài liệu bàn giao cũ.', 'E02–E03, E12')

    h('6. Kiểm chứng ngoài miền và huấn luyện trên OSV-5M')
    h('6.1. Chuyển nguyên checkpoint GeoGuessr sang OSV external',2)
    p('Đợt external dùng OSV-5M revision cff33609b56b54d8743b7ee7a416eb8433e9a681. Official test metadata có 210.122 ảnh; 169.625 ảnh ánh xạ được vào label space ban đầu. Sau lọc/audit, tập chấm có 167.048 ảnh thuộc 113 nhãn, vẫn giữ 124 đầu ra. Không huấn luyện hoặc chọn lại tau/lambda trên external test.', 'E08')
    p('Đã kiểm tra trùng byte/pixel, pHash/dHash và xác nhận nội dung, cùng kiểm tra embedding và SIFT/RANSAC cho ứng viên nghi trùng. Vùng UI/footer bị loại khi xét nội dung/hình học. Đây là các kiểm soát chống trùng đã thực thi; chưa phải bằng chứng loại sạch mọi trường hợp cùng địa điểm hoặc trùng với pretraining.', 'E08')
    suite='external_osv5m_eval_repaired_20261119_214913'
    table('Bảng 14. Không train OSV, ba checkpoint GeoGuessr chuyển nguyên sang 167.048 ảnh',HEADERS,[
      row_summary('Global',summary(suite,'external_global')),row_summary('Classwise rerank',summary(suite,'external_rerank'))], 'E03–E04, E08')
    p('Rerank đạt 55,08% Top-1 và 28,12% Macro-F1; so với global, Macro-F1 tăng nhẹ nhưng Top-1 giảm. Mức giảm lớn từ GeoGuessr cho thấy domain shift rõ. Các nhóm 1–19 và 20–99 trong bảng external kế thừa nhóm của GeoGuessr gốc; chúng có lần lượt 16.155 và 9.939 ảnh OSV, nên không được gọi là những quốc gia chỉ có vài ảnh OSV.', 'E08')
    p('Lịch sử hạ tầng: 66091 OUT_OF_MEMORY, 66206 hủy do dependency; 66806 chuẩn bị lại với RAM host 64 GB và 66808 đánh giá thành công. RAM host 64 GB và MIG GPU 35 GB là hai tài nguyên khác nhau.', 'E02, E08')
    h('6.2. Từ pilot warm-start đến bản OSV-only pretrained',2)
    p('Pilot đầu dự kiến khởi tạo checkpoint GeoGuessr, tối đa 1.000 ảnh/quốc gia và replay dữ liệu cũ. Các job 67030/67032/67034 rồi 76221/76223/76225 bị thay thế do lỗi kiểm tra metadata và timeout tải ảnh. Tiếp theo, các job 76768/76770/76772 chuyển sang 100k train, 10k validation, 10k test; trainer dùng GeoGuessr được hủy theo yêu cầu đổi khởi tạo. Job 77504 dùng pretrained gốc nhưng bị hủy khi bước dữ liệu lỗi. Các lượt này được ghi là chưa có kết quả training cuối, không gộp vào kết quả OSV-only.', 'E02, E09, E21')
    p('Bản cuối dùng StreetCLIP pretrained chính thức, LoRA và head mới; không nạp checkpoint/embedding GeoGuessr và không replay train cũ. HTTP Range reader được sửa để retry lỗi đọc, backoff và không giữ byte tải dở. Job 81243 hoàn tất chuẩn bị, sau đó 81245 train ba seed tuần tự.', 'E09')
    p('Split OSV dùng metadata GPS/sequence, chia theo ô địa lý 0,1 độ, loại sequence giao tập và giữ vùng đệm 1 km với official test cũng như train–validation theo protocol. Test 10.000 ảnh cố định có 113 nhãn; validation dùng chọn epoch/lambda. Khởi tạo từ pretrained gốc không có nghĩa là huấn luyện CLIP từ trọng số ngẫu nhiên.', 'E09')
    suite='osv_native_repair_20261120_212429'
    table('Bảng 15. Train OSV 100k/10k/10k từ pretrained, ba seed',HEADERS,[
      row_summary('Global',summary(suite,'global')),row_summary('LoRA + rerank',summary(suite,'rerank'))], 'E03–E04, E09')
    p('Bản OSV-only đạt 64,17% Macro-F1 và 64,47% Top-1 trên 10.000 test. Không lấy chênh lệch với external 167.048 ảnh làm hiệu quả nhân quả của adaptation, vì hai tập test và phân bố nhãn khác nhau. Cohort vẫn kế thừa GeoGuessr, và run này còn sử dụng helper che UI GeoGuessr trên ảnh OSV ngoài footer; đây là một hạn chế preprocessing đã được nhận diện.', 'E09')
    p('Job 111559 chuẩn bị chuyển best settings và dense XAI sang OSV, đồng thời sửa preprocessing chỉ che footer OSV. Job đã bị người dùng yêu cầu hủy trước khi train. Vì vậy chưa có kết quả OSV cho bộ setting mới hay đóng góp riêng của dense XAI.', 'E02, E09')

    h('7. LT-Soups, audit phương pháp và các đối chứng')
    h('7.1. Nhánh K-Means đầu tiên',2)
    p('Job 237631 triển khai một adaptation của LT-Soups cho StreetCLIP và dữ liệu quốc gia mất cân bằng. Trong mỗi seed, trích embedding pretrained để chọn đại diện bằng K-Means riêng từng lớp, dùng ba cap 64/256/1.024 ảnh mỗi lớp và hai tập con mỗi cap. Sáu LoRA độc lập được huấn luyện; hai mô hình mỗi mức được gộp rồi ba mức được kết hợp đệ quy với anchor. Toàn bộ quy trình lặp ba seed, tương ứng 18 lượt fine-tune thành viên.', 'E14')
    p('Warm-up head và LoRA ban đầu dùng LA tau 1; LoRA 6 epoch có EMA 0,99. Code hiện thực hóa các cập nhật B×A của LoRA rồi mới gộp delta trọng số, không trung bình hai factor B và A một cách ngây thơ. Hệ số giữ soup cũ thuộc {0,3; 0,7}, chọn bằng validation. Sau gộp, encoder được đóng băng để học lại classifier và reranker.', 'E14')
    p('Audit source thực chạy, số học merge/EMA và checkpoint không phát hiện lỗi số học đã xác nhận. Tuy nhiên, thiết kế chưa tách riêng tác động của tau 1; head khởi tạo khác paper; các cap không bắt đầu từ một nhánh gần cân bằng như recipe paper; và lịch cRT khác official. Vì vậy đây là adaptation có khai báo, không được gọi là tái lập chính xác toàn bộ LT-Soups gốc.', 'E14')
    lt='lt_soups_geolocation_20261201_171212'
    crt='lt_soups_classifier_tau05_20261203_140354'
    rr='lt_soups_tau05_reranker_20261203_155325'
    ft='lt_soups_matched_ablations_20261207_164003_full_train'
    table('Bảng 16. Chuỗi đối chứng LT-Soups và full-train, đủ ba seed',HEADERS,[
      row_summary('Baseline phát hành',BASE),
      row_summary('K-Means tau 1, global',summary(lt,'ltsoups_global')),
      row_summary('K-Means tau 1 + rerank',summary(lt,'ltsoups_rerank')),
      row_summary('Học lại classifier tau 0,5, global',summary(crt,'classifier_tau05_global')),
      row_summary('Classifier mới + reranker cũ cố định',summary(crt,'classifier_tau05_fixed_rerank')),
      row_summary('Classifier mới + reranker học lại',KMEANS),
      row_summary('Một LoRA toàn train, global',summary(ft,'ltsoups_global')),
      row_summary('Một LoRA toàn train + rerank',FULL)], 'E03–E04, E14–E16')
    h('7.2. Học lại classifier và reranker',2)
    p('Job 254390 giữ nguyên merged backbone/cache và học lại classifier với tau 0,5. Global Macro-F1 tăng từ 56,68 lên 63,09%. Ghép classifier mới với reranker cũ làm Macro-F1 giảm xuống 59,59%, cho thấy hai thành phần không thể thay độc lập mà mặc định giữ hiệu quả. Job 254421 học lại reranker tương ứng và đạt 64,62 ± 0,95%.', 'E14–E15')
    p('Kiểm định cũ ngày 07/12 sử dụng 10.000 paired bootstrap theo nhóm ảnh thị giác, phân tầng lớp. So K-Means đã học lại reranker với baseline, Macro-F1 tăng 0,29 điểm nhưng khoảng tin cậy conditional 95% là '+ci_text(OLD_STATS['metrics']['macro_f1_supported']['conditional_group_bootstrap_95ci_pp'])+' điểm, còn chứa 0. Các seed có chênh lệch −0,62; +0,65; +0,85 điểm. Chưa đủ bằng chứng nói nhánh K-Means vượt baseline ổn định.', 'E15')
    h('7.3. Đối chứng một mô hình toàn train và phục hồi job',2)
    p('Đối chứng full-train dùng một LoRA trên toàn bộ 34.997 ảnh train cho mỗi seed, không chia subset và không gộp nhiều mô hình. “Full-train” mô tả toàn bộ tập train, không phải full fine-tune mọi tham số và không dùng validation/test để học. Nó giữ warm-up/LoRA tau 1, EMA, rồi học lại classifier tau 0,5 và reranker của nhánh đối chứng.', 'E16')
    p('Job 308696 thất bại sau 6 giờ 29 phút 52 giây vì ba tệp metadata feature seed 407 bị rỗng. Seed 406 và checkpoint hợp lệ được giữ. Đã sửa ghi metadata nguyên tử và kiểm tra lỗi ghi; job 322256 tiếp tục phần còn lại, tái tạo cache hỏng và hoàn tất seed 408. Job phục hồi chạy 4 giờ 39 phút 37 giây ngày 10/12. Hai job là hai allocation của cùng một thí nghiệm logic; không coi kết quả phục hồi là một lượt full-train độc lập thứ hai.', 'E02, E16')
    p('Bản hoàn tất đạt '+percent(FULL['macro_f1_supported_mean'])+' ± '+percent(FULL['macro_f1_supported_std'])+'% Macro-F1; '+percent(FULL['top1_accuracy_mean'])+'% Top-1; '+percent(FULL['top5_accuracy_mean'])+'% Top-5. F1 nhóm 1–19 đạt '+percent(FULL['macro_f1_1-19_mean'])+'%, tăng khoảng 2,64 điểm so baseline. So K-Means đã sửa head/rerank, full-train cao hơn khoảng 0,67 điểm Macro-F1. Kết quả này chưa ủng hộ việc cần nhiều mô hình/subset để có mức điểm cao nhất trong thiết lập đã thử.', 'E03–E04, E16')
    p('Tuy vậy, so với baseline phát hành, full-train thay đồng thời tau trong warm-up/LoRA, EMA và bước học lại classifier. Không quy toàn bộ +0,96 điểm cho EMA, cRT hay riêng một yếu tố. So với K-Means, một seed full-train còn thấp hơn; kết quả ba seed và khoảng tin cậy cần được xem cùng nhau.', 'E16, E22')
    h('7.4. Đối chứng Random và phân tích bất định mới',2)
    p('Job 308698 giữ cấu trúc sáu mô hình/seed nhưng đổi K-Means thành chọn ngẫu nhiên trong từng lớp, giữ số lượng ảnh tương ứng. Đến thời điểm chốt báo cáo, job vẫn PENDING với lý do JobHeldUser, chưa train và chưa có metric. Chưa thể kết luận K-Means tốt hơn random.', 'E02')
    stats=NEW_STATS['comparisons']
    rows=[]
    for label,key in [('Full-train so baseline phát hành','full_train_vs_release'),('Full-train so K-Means đã sửa','full_train_vs_kmeans'),('Cue supervision so baseline seed 406','cues_vs_release_seed406')]:
        m=stats[key]['metrics']['macro_f1_supported']
        rows.append([label,number(m['observed_delta_pp']),ci_text(m['conditional_group_bootstrap_95ci_pp']),ci_text(m['hierarchical_seed_group_bootstrap_95ci_pp'])])
    table('Bảng 17. Paired bootstrap bổ sung khi lập báo cáo, đơn vị điểm phần trăm',['So sánh','Δ Macro-F1','95% CI theo nhóm ảnh','95% CI thêm lấy mẫu seed'],rows,'E22',[2.4,.75,1.65,1.7])
    p('Phân tích mới dùng cùng hàm paired bootstrap đã có, các dự đoán được tải về và kiểm SHA256, không train hay inference thêm. Full-train dùng 10.000 lượt, cue dùng 5.000 lượt, random seed thống kê 20261211. Lấy lại mẫu nhóm ảnh trong từng lớp, cùng lượt cho hai phương pháp và mọi seed, tính metric từng seed rồi mới trung bình. Có 7.474 nhóm thị giác trên 7.504 test.', 'E22')
    p('Full-train có CI theo ảnh không chứa 0 khi giữ ba seed hiện có cố định, nhưng CI có thêm biến động seed vẫn chạm/chứa 0. Chỉ ba seed khiến kiểm định sign-flip có độ phân giải thấp; p hai phía nhỏ nhất là 0,25. Các CI là phân tích hậu kiểm trên development test đã được xem nhiều lần, không hiệu chuẩn cho chọn hướng qua nhiều thử nghiệm. Không diễn giải tỷ lệ bootstrap dương như p-value. Với cue chỉ một seed, CI không đo được biến động huấn luyện giữa các seed.', 'E15, E22')
    figure('paired_intervals.png','Hình 4. Chênh Macro-F1 và CI 95% theo nhóm ảnh, giữ các seed hiện có cố định. Đường 0 là mốc không thay đổi; khoảng có thêm lấy mẫu seed được báo trong Bảng 17.')

    h('8. Consistency regularization và giám sát dấu hiệu địa lý')
    h('8.1. Pilot consistency regularization',2)
    p('Job 322883 chạy hai nhánh baseline và consistency cùng seed 406, mỗi nhánh đủ sáu epoch và huấn luyện reranker tương ứng. Consistency dùng ảnh gốc cùng phiên bản đổi sáng/tương phản trong [0,85; 1,15] và nén JPEG chất lượng 75–95. Không đổi hình học, không lật ảnh, không teacher và không distillation.', 'E17')
    equation('L = LA-CE + λ(t) × ½[KL(p_gốc || p_biến_đổi) + KL(p_biến_đổi || p_gốc)].')
    p('Hệ số tăng dần trong epoch đầu đến 0,1, temperature 1. Cả hai nhánh nhận gradient. Cách làm nhằm giảm nhạy với biến đổi quang học nhẹ trong khi giữ tín hiệu địa lý và bố cục.', 'E17')
    table('Bảng 18. Consistency, seed 406, đủ 7.504 test',HEADERS,[
      row_metric('Baseline tái huấn luyện cùng seed',CONSISTENCY['matched_retrained_baseline']),
      row_metric('Baseline + consistency',CONSISTENCY['consistency'])], 'E03, E17')
    p('Macro-F1 giảm khoảng 0,03 điểm; Top-1 giảm một ảnh và Top-5 tăng một ảnh. Hai nhánh gần như ngang điểm trong pilot này; chưa có bằng chứng cải thiện. Kết quả không đủ để phủ nhận mọi dạng consistency khác. Baseline tái huấn luyện có cùng Top-1/Macro-F1 với checkpoint phát hành seed 406, nhưng Top-5 lệch một ảnh; hai bản vẫn được giữ riêng trong nguồn.', 'E17')
    h('8.2. Học thêm dấu hiệu địa lý theo hướng lấy cảm hứng từ GeoReasoner',2)
    p('Sau khi đọc GeoReasoner, nhóm chọn thử giám sát dấu hiệu thị giác có ý nghĩa địa lý thay cho thêm reasoning ngôn ngữ. Job 352287 chỉ train nhánh geographic_cues mới; không train lại baseline. Nó dùng official StreetCLIP, LoRA mới zero-B, cùng head warm-up frozen ban đầu của seed 406, để giữ đối chứng gần với recipe gốc.', 'E18')
    p('Một teacher SigLIP 2 NaFlex cố định tạo nhãn giả offline trên train đã che UI. Cue bank có 26 dấu hiệu thuộc tám nhóm: kiểu cảnh, thực vật, địa hình, mặt đường, vạch đường, mái nhà, dạng công trình và tuyết. Nhóm có lựa chọn không biết; chỉ nhận khi confidence ≥ 0,70 và margin ≥ 0,20. Không biết được mask, không coi là negative. Cue phải có ít nhất 32 positive và 32 negative mới được dùng.', 'E18')
    equation('L = LA-CE quốc gia + 0,1 × masked multi-label BCE của đầu cue trên đặc trưng dùng chung.')
    p('Kết quả sinh nhãn thực tế: 13/26 cue đủ support; 46,82% ảnh train có ít nhất một cue khả dụng. Các cue mặt đường, vạch đường, mái và tuyết không vượt đủ điều kiện positive/negative trong cấu hình này; không được mô tả là đã học đầy đủ cả 26 dấu hiệu. Tất cả 34.997 ảnh vẫn tham gia loss quốc gia. Teacher không nhận country label để tạo cue, và nhãn giả chưa được con người xác minh độ chính xác.', 'E18')
    table('Bảng 19. Cue supervision, seed 406; baseline chỉ đọc kết quả cũ',HEADERS,[
      row_metric('Baseline phát hành seed 406',CUE['references']['baseline']['metrics']),
      row_metric('StreetCLIP + nhiệm vụ cue',CUE['candidate'])], 'E03, E18')
    p('Job hoàn tất lúc 19:34 ngày 10/12 sau 3 giờ 30 phút 35 giây, dù Slurm cho phép 24 giờ. Macro-F1 tăng '+number(CUE['references']['baseline']['delta_percentage_points']['macro_f1_supported'],3)+' điểm; Top-1 tăng khoảng 0,21 điểm. F1 nhóm 1–19 giảm khoảng 0,69 điểm; nhóm 20–99 tăng khoảng 0,73 điểm. Bootstrap một seed có CI Macro-F1 chứa 0. Đây là tín hiệu pilot nhỏ, chưa chứng minh cải thiện lớp cực hiếm hoặc lợi ích ổn định.', 'E02–E03, E18, E22')
    p('Đã có hai gói chuẩn bị v1/v2 vì cần giữ nguyên byte metadata của dataset để khớp checksum. Bản v1 không nộp GPU; bản v2 là source chạy của job 352287. Đã kiểm tra trọng số, tokenizer, cấu trúc tensor teacher và sau đó suy luận GPU thật đã hoàn thành trong job. Việc sửa đóng gói không được đếm thành một thí nghiệm model độc lập.', 'E18')
    p('Chưa chạy distillation country-logit, consistency model sinh hoặc một pipeline PLONK trên dataset này. Việc đọc và phân tích GeoReasoner/PLONK là hoạt động khảo sát; cue supervision là adaptation ý tưởng có khai báo, không tái lập nguyên pipeline reasoning của GeoReasoner.', 'E18–E19, E21')

    h('9. Khảo sát paper và các benchmark chưa hoàn tất')
    p('Đợt 07/12 có báo cáo khảo sát 27 nhóm công trình, kiểm tra checkpoint, source, recipe và điều kiện tái lập. Những pipeline đã đủ test như Qwen4, Qwen8, LLaVA-Mistral và GeoReasoner được nhận diện để tránh chạy lại. Danh mục paper ở phụ lục ghi rõ trạng thái; số lượng paper đã khảo sát không phải số pipeline đã đánh giá.', 'E19')
    p('Hai job 311672/311674 từng được nộp để chuẩn bị rồi đánh giá tuần tự 15 pipeline/chế độ. Theo yêu cầu chia sẻ server, cả hai đã hủy trước khi bắt đầu. StreetCLIP zero-shot được tách thành một job ngắn đã hoàn tất. PLONK mới được kiểm tra nạp checkpoint/sampler CPU bằng embedding tổng hợp, chưa chấm full-test; GAEA bị chặn khi tải base vì quota. GeoAgent, HoloGeo, GLOBE, GeoCLIP, InternVL và các LLaVA còn lại chưa có kết quả full-test mới.', 'E02, E19')
    p('Các công trình không đủ checkpoint hoặc thiếu thành phần dịch vụ/cấu hình được ghi là chỉ khảo sát hoặc chưa tái lập. Bài Around the World in 80 Timesteps đã được đọc cả phần chính/phụ lục và liên hệ với pipeline, nhưng chưa được tính vào bảng điểm benchmark của nhóm.', 'E19, E21')
    p('Các job bị hủy ngày 22/11 và job tổng hợp 17 hệ thống được ghi trong phụ lục. Vì chưa chạy hết chiến dịch, không có cơ sở nói đã hoàn tất 16 model đối chứng hoặc có báo cáo kết quả đầy đủ 17 hệ thống. Các marker chuẩn bị hoặc test trên vài ảnh chỉ là preflight, không thay thế full-test.', 'E02, E19')

    h('10. Tái lập, phát hành và vận hành server')
    p('Ngày 29/11, source phương pháp StreetCLIP LoRA 672 + rerank được đưa lên repository private, kèm code train/evaluate/predict, metadata split và hướng dẫn Slurm. Ba inference checkpoint seed 406/407/408 được đưa lên Release; đã tải ngược và đối chiếu SHA256. Mỗi gói inference khoảng 1 MB, chứa adapter/head/cấu hình và sử dụng backbone StreetCLIP đã pin riêng. Người dùng checkpoint không phải huấn luyện lại.', 'E20')
    p('Ngày 07/12 repository đổi tên thành image-geolocation-research; lịch sử, quyền private và Release được giữ. Bản phát hành ứng với mean ba seed khoảng 64,33% Macro-F1; một checkpoint riêng không tự có nghĩa là mô hình ensemble đạt đúng mean đó. Các nhánh nghiên cứu mới hơn như LT-Soups, consistency và cue supervision vẫn có source snapshot/output riêng trên HPC; báo cáo này không tự cập nhật Release.', 'E20')
    p('Các snapshot có hash source, model revision, manifest và fingerprint cache; marker completion đi cùng predictions/metrics. Chẩn đoán đã phân biệt lỗi số học với khác biệt recipe, lỗi parser với lỗi model và partial output với full-test. Các sửa metadata nguyên tử giữ checkpoint tốt và phục hồi phần còn thiếu, thay vì ghi đè kết quả cũ.', 'E03, E12, E14, E16, E18')
    p('Tài khoản binhvp dùng chung. Phạm vi báo cáo chỉ gồm job có bằng chứng thuộc GeoGuessr của DinhThienPhuc/phucdt; không lấy các job của thư mục người khác làm thành tích hay can thiệp vào chúng. Chính sách hiện hành từ 07/12 là tối đa một job dự án/một MIG 35 GB, không tự dependency chain, requeue hoặc chạy nối tiếp; giữ khoảng nghỉ khi xếp lịch. Riêng cue job có walltime 24 giờ theo yêu cầu sau cùng. Các job lịch sử tháng 11 được mô tả theo thời gian thực chạy, không gán ngược chính sách mới cho chúng.', 'E02, E21')

    h('11. Kết luận thực nghiệm và giới hạn')
    bullet('Đã hoàn tất việc ghép LoRA 672 với rerank và tái lập ba seed, đưa mốc đối chứng từ khoảng 62,09 lên 64,33% Macro-F1 trên cùng split mới.')
    bullet('XAI hậu kiểm đã được kiểm tra kỹ về gradient, logits và trọng số; XAI tham gia chọn vùng/dense pooling chưa chứng minh lợi ích riêng rõ ràng so với uniform và lựa chọn validation.')
    bullet('Linear CE tăng Top-1/Top-5 nhưng làm giảm cân bằng lớp; gate fusion chưa hiệu quả; CLAHE chỉ cho mức tăng nhỏ và không cải thiện nhóm cực hiếm.')
    bullet('LT-Soups K-Means cần sửa classifier/reranker mới đạt 64,62%; đối chứng một LoRA toàn train hiện có mean 65,29%, cho thấy chưa cần gộp nhiều mô hình để đạt mức cao nhất đã quan sát.')
    bullet('Consistency chưa cải thiện ở seed 406; cue supervision có tăng nhẹ tổng thể nhưng giảm F1 cực hiếm và chưa đủ bằng chứng ổn định. Distillation chưa chạy.')
    bullet('Benchmark VLM và GeoReasoner đã có các hàng đủ test với protocol được khai báo. Chuyển miền OSV giảm mạnh; OSV-only đã có kết quả riêng. Những pipeline đã hủy/hold/chỉ chuẩn bị đều được tách khỏi kết quả hoàn tất.')
    p('Giới hạn chung còn lại là số ảnh cực hiếm rất nhỏ, test chỉ có 111/124 nhãn, ba seed cùng một split và test đã được xem nhiều lần để định hướng nghiên cứu. Việc chống gần trùng chưa bảo đảm độc lập địa điểm và không loại sạch overlap với pretraining. NLL hay metric GPS từ paper khác không thay cho Macro-F1 quốc gia; kết quả khác dataset hoặc khác chế độ giám sát không tạo thành ablation nhân quả.', 'E01, E03, E08–E12, E22')
    p('Khi báo cáo với giảng viên, có thể khẳng định các cấu hình, lần chạy và chỉ số đã kiểm chứng ở đây. Các phát biểu về đóng góp mới riêng của XAI/K-Means/cue, độ ổn định trên seed mới và khả năng tổng quát hóa cần thêm đối chứng hoặc một tập kiểm chứng chưa dùng để chọn hướng. Báo cáo không tự đặt lịch hay nộp các thử nghiệm tiếp theo.')

    h('Phụ lục A. Danh mục đầy đủ các job sau mốc báo cáo')
    p('Thời gian ở bảng là giờ server UTC+7; elapsed là thời gian allocation, không phải độ trễ suy luận một ảnh. COMPLETED có thể là tải trọng số hoặc chuẩn bị dữ liệu. Dấu “—” ở thời gian bắt đầu nghĩa là job chưa được chạy. Các chi tiết Command/WorkDir, tài nguyên và mã thoát đầy đủ có trong Danh_muc_tat_ca_job.csv. Hai job 308696 và 322256 thuộc cùng thí nghiệm full-train.')
    jobs=read(HERE/'scoped_jobs.json')
    def shorttime(v):return '—' if v in ['Unknown','None',''] else v[8:10]+'/'+v[5:7]+' '+v[11:16]
    jobrows=[]
    for row in jobs:
        state=row['State'].split(' by ')[0]
        if row['JobIDRaw']=='308698':state='PENDING / HOLD'
        jobrows.append([row['JobIDRaw'],row['purpose'],state+'\n'+row['ExitCode'],
          shorttime(row['Start'])+' →\n'+shorttime(row['End']),row['Elapsed']])
    table('Bảng A1. '+str(len(jobrows))+' job đã xác minh quyền sở hữu dự án',
          ['Job','Nội dung','Trạng thái / exit','Bắt đầu → kết thúc','Elapsed'],jobrows,'E02',[.5,2.45,.95,1.5,1.1])

    h('Phụ lục B. Danh mục báo cáo và tài liệu ghi chép')
    p('Danh mục này giữ cả bản báo cáo trước mốc, các ghi chép theo job, bản khảo sát paper và các snapshot báo cáo LT-Soups. Những tệp trùng SHA256 là bản sao nội dung, không phải kết quả mới. Đường dẫn đầy đủ và hash nằm trong Danh_muc_bao_cao_va_nguon.csv; các tài liệu trạng thái cũ được đọc theo ngày, không thay cho trạng thái Slurm chốt trong báo cáo này.')
    catalog=read(HERE/'extended_report_catalog.json');seen={};reportrows=[]
    for i,item in enumerate(catalog,1):
        path=item['path'];note='Tài liệu thực nghiệm / ghi chép đối chiếu'
        if path.endswith('Bao_cao_NCKH_cap_nhat_20261113.docx'):note='Báo cáo gốc để xác định mốc kết thúc 12/11'
        elif '/nckh_cap_nhat/' in path or path in ['output/Bao_cao_NCKH.docx','output/Bao_cao_NCKH_nhan_dien_quoc_gia.docx']:note='Báo cáo cũ của job 10680; trước phạm vi bổ sung'
        elif 'job_10312' in path or 'fusion_job10312' in path or path.endswith(('foundation_v3_run.md','gated_v2_run.md')):note='Kết quả nền trước mốc; chỉ dùng nhận diện lịch sử'
        elif item['sha256'] in seen:note='Bản sao trùng SHA256 với mục '+str(seen[item['sha256']])
        elif '165402' in path or '165455' in path:note='Snapshot ngày 07/12, trước kết quả full-train hiện tại'
        elif 'paper_pipeline_survey' in path:note='Khảo sát 27 nhóm công trình; không phải 27 benchmark hoàn tất'
        elif path.startswith('STREETCLIP') or path.startswith(('GRADCAM','OSV_','EXTERNAL','GEOPAPER','BAN_GIAO')):note='Tài liệu phương pháp/trạng thái; cần đối chiếu với artifact cuối'
        seen.setdefault(item['sha256'],i)
        reportrows.append([str(i),path,note])
    table('Bảng B1. '+str(len(reportrows))+' báo cáo/tài liệu ghi chép', ['#','Đường dẫn trong workspace','Vai trò khi đối chiếu'],reportrows,'E21',[.3,3.7,2.5])

    h('Phụ lục C. Khảo sát 27 nhóm công trình và trạng thái thực thi')
    p('Bảng sau được cập nhật từ báo cáo khảo sát 07/12. “Chưa chạy” hoặc “chỉ khảo sát” không phải 0% accuracy. Các thông tin release/điều kiện tái lập là kết quả kiểm tra đã lưu ở đợt khảo sát, không phải tuyên bố đã thực thi toàn bộ mã tác giả. CSV Khao_sat_27_nhom_cong_trinh.csv giữ URL nguồn chính, ý tưởng và nguyên nhân chưa tái lập chi tiết.')
    survey=read(HERE/'survey_current_for_report.json')
    table('Bảng C1. Danh mục nghiên cứu', ['Công trình / nhóm','Trạng thái đến mốc báo cáo'],
          [[paper['name'],paper['report_status']] for paper in survey], 'E19',[2.2,4.3])
    p('Các tài liệu bổ sung được thảo luận sau khảo sát gồm GeoDistill, consistency regularization/consistency models và phân tích sâu GeoReasoner, EarthVision 2026, PLONK. Đây là khảo sát ý tưởng; chỉ consistency regularization và cue supervision đã chuyển thành hai job thực nghiệm mô tả ở Mục 8. Các bài mới chỉ được đọc chưa có kết quả đánh giá trên bộ dữ liệu của nhóm.', 'E21')

    h('Phụ lục D. Chỉ mục bằng chứng và tệp kèm theo')
    evidence=[
      ('E01','Báo cáo gốc và dữ liệu chuẩn','output/nckh_tong_hop_20261113/Bao_cao_NCKH_cap_nhat_20261113.docx; artifacts/streetclip_visual_split_20261110/'),
      ('E02','Slurm, job đúng dự án và trạng thái mới','analysis/report_after_xai_20261211/scoped_jobs.json; server_inventory.json; slurm_known_jobs.json'),
      ('E03','Tính lại dự đoán GeoGuessr và OSV','analysis/report_after_xai_20261211/independent_prediction_audit.json; independent_osv_audit.json'),
      ('E04','Snapshot metric/CSV gốc trên HPC','analysis/report_after_xai_20261211/server_metadata.json; all_summary_rows.json'),
      ('E05','XAI đúng checkpoint LoRA','output/analysis/streetclip_gradcam_20261113_135500/Ket_qua_XAI_LoRA_672.md; verification_summary.json'),
      ('E06','LoRA + rerank và classifier','output/analysis/streetclip_lora_rerank_20261113_185850/KET_QUA_JOB_23357.md; runs/streetclip_lora_rerank_20261113_185850/'),
      ('E07','XAI chọn vùng/dense pooling','runs/streetclip_xai_rerank_20261119_200509/test_mean_std.csv; selected_by_validation.json'),
      ('E08','OSV external','analysis/job66808_results/computed_comparison.json; runs/external_osv5m_eval_repaired_20261119_214913/complete.json'),
      ('E09','OSV-only và lịch sử thay thế','artifacts/osv_pretrained_deployment.json; runs/osv_native_repair_20261120_212429/complete.json; artifacts/osv_best_cancelled_20261123.json'),
      ('E10','Benchmark rút gọn và tái lập baseline','outputs/geoguessr_benchmark_reduced_20261123/Ket_qua_da_kiem_chung.json'),
      ('E11','Audit setting Qwen/LLaVA','analysis/benchmark_fairness_20261123/audit_summary.json'),
      ('E12','GeoReasoner và parser','analysis/georeasoner_audit_20261126/audit_summary.json; parser_reanalysis.json; runs/geopaper_native_20261126_145819/'),
      ('E13','Fusion/CLAHE/linear CE','outputs/four_jobs_audit_20261201_110819/; outputs/clahe_234058_audit_20261203_133533/; snapshot E04'),
      ('E14','LT-Soups implementation audit','outputs/lt_soups_237631_implementation_audit_20261203_134014/audit_findings.json; numerical_validation_audit.json'),
      ('E15','Đối chứng classifier/reranker và CI cũ','outputs/lt_reranker_retrain_audit_20261203_155825/; outputs/lt_soups_paired_statistics_20261207_163334/paired_statistics.json'),
      ('E16','Full-train và phục hồi','artifacts/lt_soups_recovery_20261208.deployment.json; runs/lt_soups_matched_ablations_20261207_164003_full_train/complete.json'),
      ('E17','Consistency pilot','outputs/consistency_regularization_20261208/results/comparison.json; completion_verification.json; snapshot E04'),
      ('E18','Cue supervision và nhãn giả','artifacts/geographic_cue_pilot_20261210.deployment.json; runs/geographic_cue_pilot_20261210_review_v2/comparison.json; labels/quality_report.json'),
      ('E19','Khảo sát paper và kiểm tra chưa chạy','outputs/paper_pipeline_survey_20261207/survey_and_execution.json; plonk_cpu_sampler_sanity.json; artifacts/recent_papers_short_20261207_preparation.json'),
      ('E20','Source và checkpoint phát hành','artifacts/github_streetclip_publication_20261129.json; github_checkpoint_release_20261129.json; github_repo_rename_20261207_renamed.json'),
      ('E21','Chỉ mục tài liệu và lịch sử truy cập được','analysis/report_after_xai_20261211/extended_report_catalog.json; chat_source_inventory.json; chat_messages.json; BAN_GIAO_NGU_CANH_GEOGUESSR_20261130.md'),
      ('E22','Phân tích paired mới khi lập báo cáo','analysis/report_after_xai_20261211/new_paired_statistics.json; paired_inputs_index.json; paired_report_analysis.py'),
    ]
    table('Bảng D1. Nguồn bằng chứng dùng trong nội dung',['Mã','Nội dung','Vị trí'],evidence,None,[.4,1.8,4.3])
    p('Các đường dẫn runs/... trong chỉ mục là tương đối với /datastore/binhvp/DinhThienPhuc; những đường dẫn còn lại tương đối với workspace F:/geoguessr. Snapshot E04 lưu đường dẫn gốc, hash và nội dung metadata được đọc. Các CSV giao kèm dùng giá trị đầy đủ chưa làm tròn; số hiển thị trong Word/PDF được làm tròn sau tính toán.')
    table('Bảng D2. Tệp dữ liệu kèm báo cáo',['Tệp','Nội dung'],[
      ['Danh_muc_tat_ca_job.csv','82 job, tên, mục đích, trạng thái, exit, thời gian, tài nguyên, WorkDir và SubmitLine'],
      ['Tat_ca_bien_the_va_nam_chi_so.csv','61 hàng tổng hợp sau mốc, có family/variant, mean và sample SD; giữ hàng đối chứng được dẫn lại'],
      ['Chi_tiet_tung_seed_va_ban_du_doan.csv','173 bản kết quả sau mốc, số ảnh/nhãn, metric tính lại, đường dẫn và SHA256'],
      ['Danh_muc_bao_cao_va_nguon.csv','38 báo cáo/tài liệu ghi chép, đường dẫn đầy đủ và SHA256'],
      ['Khao_sat_27_nhom_cong_trinh.csv','Nguồn chính, ý tưởng, điều kiện tái lập và trạng thái hiện tại của 27 nhóm công trình'],
      ['Kiem_chung_pham_vi_bao_cao.json','Phạm vi, đơn vị đếm, số job/metric đã đối chiếu và chính sách không nộp GPU mới']],None,[2.6,3.9])
    p('Manifest GeoGuessr đầy đủ: ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68. Manifest test OSV 10k: b7db8ddbb2d9db1ebca873b55eae2824a65d12bd22f400fe089b0d0c0e44975f. Cả hai được giữ nguyên để đối chiếu các lần chạy.')

    h('Tài liệu phương pháp tham khảo')
    references=[
      ('[1]','StreetCLIP. Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization. 2023.','https://arxiv.org/abs/2302.00275'),
      ('[2]','Menon và cộng sự. Long-tail learning via logit adjustment. ICLR 2021.','https://arxiv.org/abs/2007.07314'),
      ('[3]','Hu và cộng sự. LoRA: Low-Rank Adaptation of Large Language Models. ICLR 2022.','https://arxiv.org/abs/2106.09685'),
      ('[4]','Kang và cộng sự. Decoupling Representation and Classifier for Long-Tailed Recognition. ICLR 2020.','https://arxiv.org/abs/1910.09217'),
      ('[5]','Astruc và cộng sự. OpenStreetView-5M: The Many Roads to Global Visual Geolocation. CVPR 2024.','https://arxiv.org/abs/2404.18873'),
      ('[6]','GeoReasoner. ICML 2024; source/checkpoint tác giả được đối chiếu trong audit.','https://arxiv.org/abs/2406.18572'),
      ('[7]','LT-Soups: Bridging Head and Tail Classes via Subsampled Model Soups. 2025.','https://arxiv.org/abs/2511.10683'),
      ('[8]','Where Do Vision-Language Models Fail? World Scale Analysis for Image Geolocalization. 2026.','https://arxiv.org/abs/2604.16248'),
      ('[9]','Dufour và cộng sự. Around the World in 80 Timesteps: A Generative Approach to Global Visual Geolocation. CVPR 2025.','https://arxiv.org/abs/2412.06781'),
      ('[10]','Dror và cộng sự. The Hitchhiker’s Guide to Testing Statistical Significance in Natural Language Processing. ACL 2018. Cơ sở tham khảo kiểm định ghép cặp.','https://aclanthology.org/P18-1128/'),
    ]
    for tag,text,url in references:add('reference',text=tag+' '+text,url=url)
    p('Các tài liệu tham khảo cung cấp cơ sở phương pháp; mọi điểm số của dự án trong báo cáo lấy từ artifact đã chạy và được chỉ mục bằng E01–E22, không lấy điểm trong paper khác để thay cho kết quả thực nghiệm của nhóm.')
    return blocks


if __name__=='__main__':
    blocks=normalized_content()
    (HERE/'report_content.json').write_text(json.dumps(blocks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'blocks':len(blocks),'tables':sum(b['kind']=='table' for b in blocks),'figures':sum(b['kind']=='figure' for b in blocks)}))
