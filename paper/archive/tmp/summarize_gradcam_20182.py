from pathlib import Path
import csv
import hashlib
import json
import shutil
from statistics import mean, median
import zipfile

root = Path('F:/geoguessr')
folder = root/'output/analysis/streetclip_gradcam_20261113_135500'
occlusion = root/'output/analysis/streetclip_lora_xai_20261113'
complete = json.loads((folder/'complete.json').read_text())
rows = list(csv.DictReader((folder/'summary.csv').open()))
subset = [r for r in rows if r['selection'] == 'stratified_before_predictions']
assert len(rows) == 16 and len(subset) == 12
assert hashlib.sha256((occlusion/'complete.json').read_bytes()).hexdigest() == complete['occlusion_complete_sha256']
assert hashlib.sha256((occlusion/'case_selection.json').read_bytes()).hexdigest() == complete['selection_sha256']
for original, dest in [('summary.csv', 'occlusion_frozen_vs_lora_summary.csv'),
                       ('complete.json', 'occlusion_complete.json')]:
    shutil.copyfile(occlusion/original, folder/dest)
evidence = [json.loads(p.read_text()) for p in sorted(folder.glob('*/evidence.json'))]
stats = {
    'cases': 16, 'stratified_cases': 12, 'outcome_selected_cases': 4,
    'max_attribution_vs_inference_logit_difference': max(r['attribution_vs_inference_max_logit_difference'] for r in evidence),
    'class_logit_zero_positive_maps': sum(r['gradient_checks']['class_logit']['zero_positive_map'] for r in evidence),
    'contrastive_zero_positive_maps': sum(r['gradient_checks']['contrastive_margin']['zero_positive_map'] for r in evidence),
    'gradcam_contrastive_top3_mean_drop': mean(float(r['gradcam_margin_top3_joint_drop']) for r in subset),
    'gradcam_contrastive_top3_median_drop': median(float(r['gradcam_margin_top3_joint_drop']) for r in subset),
    'occlusion_top3_mean_drop': mean(float(r['occlusion_top3_joint_drop']) for r in subset),
    'random_top3_mean_drop': mean(float(r['random_mean_joint_drop']) for r in subset),
    'gradcam_positive_drop_cases': sum(float(r['gradcam_margin_top3_joint_drop']) > 0 for r in subset),
    'gradcam_greater_than_random_mean_cases': sum(float(r['gradcam_margin_top3_joint_drop']) > float(r['random_mean_joint_drop']) for r in subset),
}
(folder/'verification_summary.json').write_text(json.dumps(stats, indent=2)+'\n')
note = '''# Kết quả XAI cho StreetCLIP LoRA 672

Ngày tổng hợp 13/11/2026. Job occlusion 16968 hoàn tất trong 52 giây; job
Grad-CAM 20182 hoàn tất trong 53 giây. Cả hai có trạng thái COMPLETED, exit 0:0.

## Mô hình và dữ liệu

Hai cách giải thích dùng đúng cùng checkpoint LoRA 672 × 294, seed 407, epoch 6.
Seed được chọn theo Macro-F1 validation, không chọn theo điểm test. Phân hoạch
là split mới đã gom ảnh gần trùng, có 7.504 ảnh test và 124 đầu ra. XAI thực hiện
trên 16 ảnh minh họa: 12 ảnh được chọn phân tầng trước khi đọc dự đoán, ba nhãn
khác nhau ở mỗi nhóm tần suất; bốn ảnh bổ sung được chọn theo kết quả để minh họa
ca sửa đúng và đổi sai. Bốn ảnh này không tham gia thống kê trung bình phía dưới.

Đây là bước giải thích checkpoint có sẵn, không huấn luyện lại hoặc cải thiện điểm
phân loại. Các số đo accuracy và Macro-F1 của thí nghiệm LoRA trước được giữ nguyên.

## Kiểm tra kỹ thuật

- Đủ 16 PNG, 16 bộ CAM thô NPZ và 16 evidence JSON.
- Cả Grad-CAM chuẩn và contrastive có gradient patch khác 0 trên tất cả 16 ảnh.
  Không có bản đồ dương toàn 0. CAM thô hữu hạn và có lưới 21 hàng × 48 cột.
- Target layer là layer_norm1 của block cuối, trước attention cuối; CLS bị loại
  trước khi dựng bản đồ không gian. Heatmap được bỏ padding theo đúng letterbox.
- Dự đoán tái tạo khớp kết quả đã lưu. Chênh lệch logit lớn nhất giữa forward
  dùng cho attribution và forward inference trên những ảnh này là 0.
- Job xác nhận trọng số adapter không đổi. Hash checkpoint và manifest khớp
  giữa occlusion, Grad-CAM và dữ liệu đã tải về máy.

## Cách đọc ảnh

Mỗi hình gồm bốn ô:

1. Trên trái: ảnh đã che giao diện, nhãn thật và nhãn dự đoán.
2. Trên phải: Grad-CAM chuẩn, lấy gradient của logit nhãn dự đoán.
3. Dưới trái: Grad-CAM contrastive, lấy gradient của logit Top-1 trừ Top-2.
4. Dưới phải: occlusion, đo thay đổi của cùng chênh lệch Top-1 trừ Top-2 khi che
   từng ô trong lưới 4 × 6.

Grad-CAM biểu diễn phần dương sau ReLU, chuẩn hóa riêng từng map về 0–1. Vùng
sáng có giá trị CAM lớn hơn tương đối trong map đó. Occlusion có dấu: đỏ là che
vùng làm giảm lợi thế Top-1, xanh là che vùng làm tăng lợi thế. Hai loại màu không
cùng đơn vị, không so trực tiếp độ sáng hay độ đỏ giữa hai phương pháp.

## Kiểm tra che ba vùng trên 12 ảnh chọn phân tầng

Đầu tiên, lấy bản đồ Grad-CAM contrastive, tính giá trị trung bình trong mỗi ô
của lưới 4 × 6 rồi che đồng thời ba ô cao nhất. So với cách chọn ba ô từ occlusion
và 16 lượt chọn ba ô ngẫu nhiên có cùng diện tích trên mỗi ảnh. Nhãn Top-1 và
runner-up của ảnh gốc được giữ cố định.

| Cách chọn ba ô | Mức giảm chênh lệch logit trung bình |
|---|---:|
| Grad-CAM contrastive | 0,375 |
| Occlusion | 1,689 |
| Ngẫu nhiên | −0,012 |

Grad-CAM contrastive chỉ cho mức giảm dương ở 5/12 ảnh, và lớn hơn mức giảm trung
bình ngẫu nhiên ở 6/12 ảnh. Trung vị của mức giảm là khoảng −0,076; trung bình
dương bị kéo lên bởi một số ca có mức giảm lớn. Vì vậy, trên tập ảnh này,
Grad-CAM contrastive chưa cho thấy khả năng chọn vùng ổn định theo phép kiểm tra
che vùng đã dùng. Không nên diễn giải mọi vùng sáng như một bằng chứng đáng tin
cậy về vật thể mà mô hình sử dụng.

Đối chứng này có giới hạn: ba ô occlusion được chọn từ chính phép đo che từng ô,
nên có lợi thế trong phép kiểm tra cùng loại. Che nhiều ô đồng thời còn có tương
tác phi tuyến; mức giảm có thể âm dù từng ô riêng lẻ có mức giảm dương. Chỉ 12 ảnh
không đủ để kết luận phương pháp nào tốt hơn nói chung. Grad-CAM chuẩn theo logit
lớp có mục tiêu khác và chưa được định lượng riêng bằng phép kiểm tra này.

## Ví dụ đã xem trực quan

- 06_20-99, Slovenia: frozen dự đoán Slovakia, LoRA sửa thành Slovenia.
  Grad-CAM chuẩn nổi bật quanh dải nhà và rìa đường, còn bản contrastive lan rộng
  ở trời, cỏ và một số vùng gần mặt nạ. Che ba ô do bản contrastive chọn cho mức
  giảm −0,072, trong khi ba ô occlusion chọn cho mức giảm 1,018. Đây là ví dụ mô
  hình dự đoán đúng nhưng chất lượng chọn vùng của Grad-CAM cần kiểm tra thêm.
- 03_1-19, Madagascar: cả frozen và LoRA dự đoán đúng. Các điểm sáng Grad-CAM
  nằm rải quanh mặt tiền công trình, phần đường và vùng có người. Đây là quan sát
  vị trí trên ảnh, chưa chứng minh mô hình nhận diện đúng từng loại vật thể.
- 13_rare_fixed, Madagascar: frozen đoán Bhutan, LoRA sửa đúng Madagascar.
  Đây là ca chọn theo kết quả, dùng để phân tích lỗi, không đưa vào trung bình.
- 14_rare_harmed, China: frozen đoán China đúng, LoRA đổi sang Mongolia sai.
  Grad-CAM nổi bật quanh khu vực đồ trưng bày; che ba ô theo contrastive làm giảm
  lợi thế Mongolia 1,834. Điều này giải thích một phần dự đoán sai; XAI không bảo
  đảm dự đoán đúng và chưa chứng minh mô hình hiểu nội dung đồ trưng bày.

## Hướng sử dụng kết quả

Dùng hai heatmap bổ sung cho nhau khi phân tích lỗi. Giữ occlusion làm kiểm tra
tác động của việc che vùng; Grad-CAM giúp xem quy gán ở mức patch nhưng cần đối
chiếu trước khi dùng để chọn crop hoặc trích feature. Chưa có thí nghiệm dùng
Grad-CAM để tăng điểm, chưa tự động thêm phương pháp này vào classifier.

Các bước nghiên cứu tiếp theo có thể là đánh giá deletion/insertion có kiểm soát
trên tập ảnh lớn hơn, tách riêng mục tiêu class-logit và contrastive, thử mức
che khác nhau và kiểm tra phụ thuộc vào layer. Nếu thử HiResCAM hoặc LayerCAM
thì cần cùng checkpoint, ảnh và quy tắc đánh giá; hiện chưa chạy các hướng đó.

## Tệp đi kèm

summary.csv chứa kiểm tra che ba ô của Grad-CAM theo từng ảnh.
occlusion_frozen_vs_lora_summary.csv chứa dự đoán frozen và LoRA để đối chiếu.
verification_summary.json chứa các số tổng hợp. Mỗi thư mục ca có PNG so sánh,
raw_cam.npz gồm map dương và map có dấu trước ReLU, cùng evidence.json.
run.json và complete.json lưu hash, layer, seed, manifest và phương pháp.

Tài liệu phương pháp: https://arxiv.org/abs/1610.02391 và
https://jacobgil.github.io/pytorch-gradcam-book/vision_transformers.html.
'''
(folder/'Ket_qua_XAI_LoRA_672.md').write_text(note, encoding='utf-8')
archive = root/'output/XAI_StreetCLIP_LoRA672_job20182.zip'
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for path in sorted(folder.rglob('*')):
        if path.is_file():
            z.write(path, path.relative_to(folder.parent).as_posix())
print(json.dumps({'statistics': stats, 'note': str(folder/'Ket_qua_XAI_LoRA_672.md'),
                  'zip': str(archive), 'zip_bytes': archive.stat().st_size}, ensure_ascii=False, indent=2))
