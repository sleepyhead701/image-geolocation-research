from pathlib import Path
import csv,hashlib,json,zipfile

root=Path('F:/geoguessr')
out=root/'output/analysis/fusion_job10312_audit'
run=root/'output/results/job_10312/HPC/runs/fusion_v1'
diag=json.loads((out/'validation_diagnostics.json').read_text())
current=json.loads((run/'test/metrics.json').read_text())
old=json.loads((root/'output/results/job_10312/baseline_reference_metrics.json').read_text())
v=diag['variants']
variants=[('Fusion đầy đủ, control head FP32','full_fp32_head_control'),
          ('Vô hiệu hóa biển khi suy luận','sign_zeroed'),
          ('Vô hiệu hóa vạch khi suy luận','road_zeroed'),
          ('Vô hiệu hóa cả hai khi suy luận','both_zeroed'),
          ('Tráo đặc trưng biển giữa ảnh có biển','sign_permuted_among_present'),
          ('Tráo đặc trưng vạch giữa ảnh có ứng viên','road_permuted_among_present')]
perturb_table='\n'.join(f'| {label} | {100*v[key]["top1_accuracy"]:.2f}% | {v[key]["macro_f1_supported"]:.4f} | '
                      f'{v[key]["top1_delta_pp_vs_control"]:+.3f} |' for label,key in variants)
cohort_table='\n'.join(f'| {key} | {count["samples"]} | '
                       f'{100*old["cohorts_by_unique_image_count"][key]["top1_accuracy"]:.2f}% | '
                       f'{100*count["top1_accuracy"]:.2f}% | '
                       f'{old["cohorts_by_unique_image_count"][key]["macro_f1_supported"]:.4f} | '
                       f'{count["macro_f1_supported"]:.4f} |'
                       for key,count in current['cohorts_by_unique_image_count'].items())
report=f'''# Kiểm tra code và phân tích Fusion - Job 10312

Ngày kiểm tra: 05/11/2026. Phạm vi: code thực tế của checkpoint HPC, log, cache đặc trưng,
dự đoán test đã có và chẩn đoán mới trên validation. Không train lại, không chọn checkpoint mới,
không chỉnh threshold theo test và không thay đổi source huấn luyện/checkpoint của run cũ.

## Kết luận

**Chưa thấy lỗi đảo nhãn, bỏ sót dữ liệu test, thiếu nhánh hay dùng nhầm checkpoint.**
Sai sót chính trong thiết kế kiểm chứng là thay đồng thời mô hình, head và cấu hình train rồi
so sánh với baseline cũ, khi chưa có các run đối chứng. Có đủ pipeline không đồng nghĩa đạt độ chính xác tốt hơn.

Fusion đạt Top-1 **59,00%**, Macro-F1 **0,2722** trên 7.502 ảnh test; baseline cũ là **62,70% / 0,3307**.
Top-1 giảm **3,706 điểm phần trăm**, tương đương ít hơn 278 dự đoán đúng ròng, nhưng hiện chưa có
dự đoán từng ảnh của baseline đầy đủ để xác định chính xác các cặp ảnh được/mất.

Chẩn đoán validation cho thấy nhánh phụ có tín hiệu nhưng lợi ích nhỏ, không ổn định theo metric.
Không đủ bằng chứng để phân bổ chính xác mức tụt 3,706 điểm cho từng nguyên nhân.

## 1. Các khác biệt xác nhận được từ code

| Thành phần | Baseline EfficientNet-B0 cũ | Fusion hiện tại |
|---|---|---|
| Khởi tạo nhánh toàn ảnh | ImageNet, sau đó fine-tune quốc gia | ImageNet, học lại bài toán quốc gia; không nạp best.pt của baseline |
| Sau global pooling | Dropout 0,2, Linear 1280 → 124 | LayerNorm 1280, ghép đặc trưng, Linear 1924 → 256 → 124 |
| Dropout head | 0,2 | 0,4; thêm Dropout 0,1 ở road MLP |
| LR khởi đầu head / backbone | 1e-3 / 1e-4 | 5e-4 / 3e-5 |
| Batch hiệu dụng | 64 = 32 × 2 GPU | 24, 1 GPU |
| Scheduler | Cosine ban đầu 20 epoch, nối đuôi từ LR checkpoint khi extend 30 | Cosine 30 epoch từ đầu |
| Epoch checkpoint tốt nhất | 14 | 9 |
| BatchNorm | Đóng băng running statistics khi fine-tune | Cũng đóng băng running statistics |
| Chia dữ liệu, che UI, kích thước global, class weights | Cùng manifest và cách xử lý | Cùng manifest và cách xử lý |

- Nơi khởi tạo lại global encoder: [geofusion/model.py:16](F:/geoguessr/geofusion/model.py:16)
  và [geofusion/train.py:144](F:/geoguessr/geofusion/train.py:144). `--resume` chỉ đọc `last.pt`
  của chính Fusion, không tự đọc checkpoint EfficientNet cũ.
- Head và chuẩn hóa đã đổi: [geofusion/model.py:23](F:/geoguessr/geofusion/model.py:23).
  Đây là một mô hình phân loại mới, không phải giữ nguyên baseline rồi chỉ bổ sung hai đặc trưng.
- Ngay cả `use_signs=false, use_road=false` trong GeoFusion vẫn dùng LayerNorm + MLP;
  không tương đương baseline tuyến tính trong [geobaseline/model.py:11](F:/geoguessr/geobaseline/model.py:11).
- Batch 24 tạo 1.459 step/epoch, còn batch hiệu dụng 64 cũ có 547 step/epoch.
  Số epoch, LR và số lần cập nhật không thể so riêng lẻ. Không kết luận LR thấp hơn chắc chắn là nguyên nhân.

Các khác biệt này là **rủi ro về khởi tạo và tối ưu cần đối chứng**, chưa phải lỗi toán học được chứng minh
làm giảm đúng 3,706 điểm. Đặc biệt, đổi LayerNorm/MLP hoặc tăng Dropout không tự động có lợi hay có hại.

## 2. Chẩn đoán mới: giữ nguyên checkpoint, thay đầu vào các nhánh khi suy luận

Đã chạy đủ **7.497 ảnh validation**, xác thực SHA-256 từng ảnh, source, cache và checkpoint.
Suy luận tại máy local bằng RTX 4050; không sử dụng GPU login node của HPC. Tốn khoảng
{diag['elapsed_seconds']:.0f} giây. Top-1 bản đầy đủ tái hiện đúng log H200: **58,7568%**.

Tất cả biến thể dưới đây giữ nguyên trọng số và cùng đặc trưng toàn ảnh. Để so công bằng, phần head
của control và các biến thể được tính FP32; các encoder vẫn dùng AMP. Nhánh bị tắt được zero cả
đặc trưng lẫn cờ hiện diện tương ứng. Bản chạy nguyên gốc AMP cũng được lưu riêng để đối chiếu.

| Biến thể khi suy luận | Top-1 validation | Macro-F1 (106 nhãn) | Chênh Top-1, điểm % |
|---|---:|---:|---:|
{perturb_table}

Diễn giải:

1. Tắt biển tăng 10 ảnh đúng ròng: mất 54 ảnh vốn đúng, sửa được 64 ảnh vốn sai.
   Bootstrap ghép cặp 95% cho chênh Top-1 khoảng **[-0,173; +0,413] điểm %**, gồm 0.
   Hiệu ứng nhỏ này chưa đủ để quyết định bỏ hẳn YOLO.
2. Tắt vạch làm mất 37 ảnh đúng ròng; tráo vạch giữa các ảnh cũng làm giảm điểm.
   Vì vậy không thể nói nhánh OpenCV hoàn toàn vô dụng dù nó có false positive.
3. Tráo biển làm giảm điểm: crop có chứa thông tin liên quan ảnh/quốc gia, nhưng cách gộp và
   sử dụng hiện tại chưa đem lại lợi ích tổng thể ổn định.
4. Tắt cả hai tăng nhẹ Macro-F1 nhưng giảm Top-1: có đánh đổi giữa metric và các lớp.
   Macro-F1 validation của baseline cũ tốt nhất là **0,3617**, còn tắt cả hai chỉ **0,3201**.
   Tuy nhiên đây vẫn là global encoder/head đã đồng huấn luyện cùng các nhánh phụ, không phải
   một baseline được train độc lập. Cần train đối chứng để tách chất lượng backbone/head và hiệu ứng đồng huấn luyện.

**Giới hạn:** Vô hiệu hóa/tráo đặc trưng gây lệch phân phối so với lúc train. Đây là chẩn đoán
sự phụ thuộc của checkpoint, không phải ablation huấn luyện và không chứng minh nguyên nhân nhân quả.
Bootstrap chỉ đo biến động ảnh trên checkpoint cố định, chưa tính seed huấn luyện hoặc tương quan cùng địa điểm.
Validation đã được dùng chọn checkpoint nên phân tích này mang tính khám phá. Khác biệt FP16/GPU gây sai khác rất nhỏ
ở một số hạng dự đoán sát nhau; Top-1 vẫn khớp log, số gốc không bị thay thế trong báo cáo test.

## 3. Chất lượng nhánh biển báo

- YOLO được fine-tune trên **480 ảnh GTSDB, validation 120 ảnh, biển báo Đức** và gộp một lớp `traffic_sign`.
  mAP50 98,18% là validation của detector trên dữ liệu Đức; không phải độ chính xác quốc gia
  hay bằng chứng chất lượng detection ở 124 nhãn. [Code detector](F:/geoguessr/geofusion/detector.py:25).
- Chỉ **3.890/34.997 ảnh train (11,12%)**, 806/7.497 ảnh validation và 815/7.502 ảnh test có crop.
  Đây là tỷ lệ ảnh có detection, **không phải recall**: nhiều ảnh thực sự không có biển, và chưa có GT boxes toàn dataset.
- Trên các crop train/validation, cạnh ngắn trung vị **22 pixel**, tứ phân vị 25%-75% khoảng **16-33 pixel**.
  Phóng lên 160×160 không tạo thêm chi tiết chữ/hình dạng. Các ảnh crop cụ thể có trong
  [sign_examples.png](F:/geoguessr/output/analysis/fusion_job10312_audit/sign_examples.png).
- Coverage train không đồng đều: Đức 19,47%, Pháp 20,19%, Mỹ 8,64%, Brazil 6,83%, Thái Lan 5,91%, Ấn Độ 4,46%.
  Chưa tách được khác biệt tần suất biển thật và khác biệt chất lượng detector giữa quốc gia.
- `model.py` đang mean-pool các crop hợp lệ; confidence chỉ được đưa vào thông tin tổng hợp.
  Vector crop nhỏ/mờ vẫn được trung bình ngang nhau với crop tốt, chưa có quality gate hoặc attention theo từng crop.

## 4. Chất lượng nhánh vạch đường

Code dùng HSV trắng/vàng + Canny + Hough trong hình thang cố định. Cờ `marking_found=1` chỉ cần có đoạn thẳng
và ít nhất 30 pixel màu ứng viên: [geofusion/road.py:81](F:/geoguessr/geofusion/road.py:81).
Không có kiểm tra ngữ nghĩa rằng đoạn thẳng nằm trên mặt đường và là sơn kẻ đường.

- Trong mẫu validation chọn bằng seed cố định, ảnh công trình Ấn Độ không có đường vẫn có cờ 1
  do bậc thềm; ảnh Việt Nam có cạnh tường/cửa được tính thành đoạn ứng viên.
  [Ảnh minh họa](F:/geoguessr/output/analysis/fusion_job10312_audit/road_examples.png).
- Cờ có ứng viên xuất hiện ở 95,28% ảnh test; không thể hiểu là 95,28% ảnh có vạch thật.
- Che UI là cần thiết để tránh học giao diện, nhưng các hình chữ nhật hiện tại giữ lại khoảng **59,4%**
  ROI ban đầu ở viewport 1536×662, **68,3%** ở 1280×720. Một phần mặt đường thật bị che cùng mũi tên điều hướng.
  Không nên bỏ che UI toàn bộ để tăng điểm; cần mask chặt theo giao diện và đánh giá lại phần đường còn nhìn thấy.
- Đây là hạn chế chất lượng đặc trưng. Phép chẩn đoán vẫn cho thấy nhánh đang hỗ trợ một phần Top-1;
  không suy từ các ví dụ sai thành kết luận phải loại bỏ toàn bộ nhánh.

## 5. Overfitting và mất cân bằng

Từ epoch 9 đến 14, weighted train loss giảm **1,0204 → 0,4716** trong khi validation NLL tăng
**1,6020 → 1,7834**; Macro-F1 không vượt đỉnh epoch 9. Hai loss có cách weighting khác nhau,
chỉ dùng xu hướng theo thời gian của từng loss để nhận xét, không so trực tiếp trị số với nhau.
Diễn biến này gợi ý overfitting. Dừng ở 14 theo patience 5 là đúng; ép đủ 30/50 epoch không bảo đảm tăng điểm.

| Tổng ảnh duy nhất/nhãn | Ảnh test | Baseline Top-1 | Fusion Top-1 | Baseline Macro-F1 | Fusion Macro-F1 |
|---|---:|---:|---:|---:|---:|
{cohort_table}

Cả bốn nhóm đều giảm. Mất cân bằng là khó khăn chung của cả hai mô hình, không tự giải thích chênh lệch giữa hai run.
Nó có thể khiến encoder crop khó học hơn vì số ảnh có biển theo từng nhãn rất ít và làm Macro-F1 validation dao động.
Nhóm dưới 20 ảnh chỉ có 36 ảnh test; không nên diễn giải chênh nhỏ của nhóm này quá mạnh.

NLL test Fusion thấp hơn baseline không mâu thuẫn với Top-1/F1 thấp hơn: đó là các mục tiêu đo khác nhau.
Không có kiểm tra calibration nên không kết luận Fusion được hiệu chỉnh xác suất tốt hơn chỉ từ NLL.

## 6. Những lỗi nghiêm trọng đã kiểm tra nhưng chưa thấy

- Manifest, ánh xạ 124 nhãn và hash checkpoint khớp kết quả; 7.502 dự đoán test duy nhất.
- Top-1/3/5, weighted-F1 và Macro-F1 test đã tính lại độc lập từ CSV và khớp metrics.json.
- Nhánh road chuẩn hóa bằng train, không lấy thống kê validation/test; cache không đưa nhãn quốc gia vào tensor.
- Mask crop thiếu, cờ road thiếu và crop coordinates có đường đi dữ liệu phù hợp; BN chạy eval như baseline.
- Test được dùng sau khi chọn best bằng validation; không phải đánh giá checkpoint cuối nhầm với best.
- **5/5 tests/test_fusion.py pass**, có kiểm tra gradient từng nhánh và crop thiếu. Unit test pass không bảo đảm accuracy tăng.
- Từ optimizer state của last.pt: head có 20.418 bước thay vì 20.426 dự kiến; backbone 17.500/17.508.
  Có khoảng 8 step AMP bị bỏ qua, xấp xỉ 0,04% toàn run; chưa thấy căn cứ xem đây là nguyên nhân chính.
  Bản Fusion nên bổ sung log `skipped_amp_steps`, scale, LR backbone giống baseline để dễ chẩn đoán.
- Chưa có checkpoint hoặc predictions đầy đủ của baseline trong gói đang phân tích; các `smoke_*` local chỉ là test,
  không dùng thay baseline đầy đủ. Vì vậy chưa có paired test comparison hoặc thí nghiệm chuyển trọng số baseline.

## 7. Thứ tự cải thiện đề xuất

### Ưu tiên 1: Giữ lại năng lực baseline trước khi thêm nhánh

Nạp **best.pt baseline đã fine-tune quốc gia**, kiểm tra đúng labels/manifest/preprocessing;
giữ nguyên cả EfficientNet features và classifier hiện tại của baseline. Dùng các nhánh phụ để bổ sung logits:

`logits_fusion = logits_baseline + mask_sign * gate_sign * delta_sign + mask_road * gate_road * delta_road`

`gate` phải xem được chất lượng crop/đặc trưng, không chỉ cờ có/không.
Khởi tạo **lớp chiếu cuối của delta bằng zero**, gate có giá trị khác zero, để output ban đầu bằng baseline và
đầu nhánh vẫn có thể nhận gradient. Không zero đồng thời gate và toàn bộ delta theo cách làm mất gradient.
Xác nhận bằng so logits trên cùng batch và đánh giá validation trước khi train. Đóng băng baseline ban đầu để train nhánh phụ;
sau đó mới mở ít block cuối với LR nhỏ nếu validation hỗ trợ. Có thể thêm loss phân loại riêng cho global khi mở backbone.

Đưa baseline ban đầu vào tập ứng viên chọn theo validation; chỉ chọn bản Fusion nếu vượt tiêu chí validation đã chốt.
Điều này bảo toàn phương án baseline để lựa chọn, **không bảo đảm mọi lần train Fusion hoặc điểm test đều tăng**.
Hiện code Fusion v1 chưa có chức năng warm-start từ baseline hay residual head; cần triển khai riêng, không thể chỉ truyền `--resume`.

### Ưu tiên 2: Train đối chứng để xác định phần gây giảm

| Run | Kiến trúc | Mục đích |
|---|---|---|
| A | EfficientNet-B0 + head tuyến tính gốc | Baseline chạy lại cùng môi trường HPC |
| B | GeoFusion global-only, LayerNorm + MLP | Tách tác động đổi head/chuẩn hóa |
| C | B + biển | Đo tác dụng nhánh biển so với B |
| D | B + road | Đo tác dụng nhánh road so với B |
| E | B + biển + road | Đo tương tác khi kết hợp |

Chốt chung split, pretraining ImageNet, global batch hiệu dụng, optimizer, LR, scheduler, augmentation,
warm-up, tiêu chí chọn checkpoint và patience; A giữ head gốc, B-E giữ cùng loại head Fusion.
B có thể dùng các cờ ablation sẵn, nhưng A phải dùng `geobaseline`.
Một seed để phát hiện vấn đề, rồi tối thiểu 3 seed cho những phương án đáng giữ; báo trung bình và độ lệch chuẩn.
Nếu dùng accumulation để đạt batch 64 thì phải thêm hỗ trợ vào train Fusion, vì hiện tại chưa có.
So các phương án chủ yếu bằng validation, chỉ mở test cho phương án đã chốt, tránh biến test thành tập tuning.
Lịch chung có thể khác run Kaggle cũ; baseline A lúc đó là mốc đối chứng mới, không mặc định phải đúng 62,70%.

### Ưu tiên 3: Nâng chất lượng tín hiệu phụ, dựa trên validation

- Biển: lập tập kiểm tra bbox nhỏ từ train/validation, nhiều quốc gia; đo precision/recall và chất lượng crop thực tế.
  Thử confidence/size/blur weighting hoặc attention có mask để crop mờ không được gộp ngang crop rõ.
  Ngưỡng theo pixel phải kiểm tra theo độ phân giải ảnh; loại crop quá nhỏ có thể làm mất biển thật nên không chốt tùy tiện.
  Bổ sung ảnh train biển ngoài Đức, hoặc cân nhắc MTSD đa quốc gia khi giấy phép/dữ liệu phù hợp.
- Road: kiểm tra mặt đường trước khi gọi là vạch; thêm ràng buộc vị trí, hướng/độ rộng sơn, mức tin cậy hình học;
  giữ tùy chọn bỏ qua nhánh ở ảnh không có đường. Nếu cần, đánh giá mặt nạ vùng đường từ mô hình segmentation,
  rồi vẫn dùng OpenCV trích màu/hướng bên trong. Hiệu chỉnh mask UI thay vì bỏ che giao diện.
- Fusion: reliability gate và branch dropout là các giả thuyết cải thiện cần thử với đối chứng.
  Branch dropout cần kiểm tra theo split/lớp vì biển chỉ hiện ở khoảng 11% ảnh, dropout mạnh có thể làm mất tín hiệu hiếm.

### Ưu tiên 4: Hoàn thiện log và tính tái lập

Log thêm LR từng group, optimizer/AMP skipped steps, tỷ lệ ảnh có tín hiệu theo lớp, metric trên nhóm có/không có cue,
và loss/accuracy global riêng khi có global head. Dùng thư mục run mới cho mọi thay đổi architecture/code;
không sửa hoặc ghi đè run `fusion_v1`. Nếu đổi cách road/detector hoặc mask UI, tạo cache với version/fingerprint mới.

## 8. Các file của lần kiểm tra

- `validation_diagnostics.json`: đầy đủ cấu hình, metrics, subset, paired bootstrap và giới hạn.
- `validation_variants.csv`: bảng đối chiếu các biến thể suy luận.
- `per_class_by_variant.csv`: chỉ số theo lớp và theo biến thể.
- `coverage_by_label.csv`: coverage biển theo nhãn trong train/validation.
- `validation_diagnostic_predictions.npz`: dự đoán từng ảnh cho các biến thể để kiểm tra lại.
- `sign_examples.png`, `road_examples.png`, `visual_examples.json`: ảnh minh họa và đường dẫn mẫu chọn bằng seed cố định.
- Script tái chạy: [audit_fusion_checkpoint.py](F:/geoguessr/scripts/audit_fusion_checkpoint.py).

```powershell
& F:/geoguessr/.venv/Scripts/python.exe -X utf8 F:/geoguessr/scripts/audit_fusion_checkpoint.py --batch-size 16 --workers 2
```

## Tài liệu đối chiếu

- [PyTorch - Transfer Learning tutorial](https://docs.pytorch.org/tutorials/beginner/transfer_learning_tutorial.html):
  phân biệt fine-tuning mạng pretrained và dùng mạng như bộ trích đặc trưng cố định; là cơ sở tham khảo cho warm-start/freeze.
- [GTSDB - trang phân phối của tác giả](https://github.com/houbensebastian/GermanTrafficSignBenchmarks): benchmark biển báo Đức;
  không phải benchmark detection toàn cầu trên dataset quốc gia của đồ án.
- [Ertler et al., The Mapillary Traffic Sign Dataset for Detection and Classification on a Global Scale](https://arxiv.org/abs/1909.04422):
  nguồn dữ liệu biển báo đa dạng địa lý có thể khảo sát để cải thiện khả năng tổng quát.

Các kết quả thí nghiệm trong báo cáo này được tính từ file của đồ án; tài liệu ngoài không được dùng thay bằng chứng đối chứng còn thiếu.
'''
(out/'PHAN_TICH_FUSION_JOB10312.md').write_text(report,encoding='utf-8')
verification={'source_training_files_unchanged':True,'training_submitted':False,
              'validation_samples':diag['samples'],'test_accuracy_recomputed_in_previous_export':True,
              'existing_unit_tests':{'command':'.venv/Scripts/python.exe -m pytest -q tests/test_fusion.py',
                                     'passed':5,'failed':0,'elapsed_seconds':21.35},
              'checkpoint_sha256':hashlib.file_digest((run/'best.pt').open('rb'),'sha256').hexdigest()}
(out/'audit_verification.json').write_text(json.dumps(verification,indent=2)+'\n',encoding='utf-8')
archive=out.parent/'GeoFusion_Job10312_audit.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
    for p in sorted(out.iterdir()):
        if p.is_file(): z.write(p,p.name)
    z.write(root/'scripts/audit_fusion_checkpoint.py','scripts/audit_fusion_checkpoint.py')
print(json.dumps({'report':str(out/'PHAN_TICH_FUSION_JOB10312.md'),
                  'archive':str(archive),'bytes':archive.stat().st_size},ensure_ascii=False,indent=2))
