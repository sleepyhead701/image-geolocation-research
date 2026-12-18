# XAI chọn vùng ảnh và đặc trưng cho StreetCLIP LoRA + rerank

Khảo sát và thiết kế ngày 19/11/2026. Đối chứng chính: job 23357,
Macro-F1 64,32% (trung bình ba seed), cùng split mới 7.504 ảnh test.
Không dùng điểm test để chọn cấu hình trong thí nghiệm mới.

## Các bài báo đã đọc và phạm vi áp dụng

1. **Zhang et al., Finer-CAM, CVPR 2025.**
   [Paper](https://arxiv.org/abs/2501.11309),
   [bản đầy đủ](https://arxiv.org/html/2501.11309v1),
   [code tác giả](https://github.com/Imageomics/Finer-CAM).
   Bản đồ cho một lớp có thể chỉ nhấn mạnh những dấu hiệu chung với lớp dễ
   nhầm. Finer-CAM thay mục tiêu bằng hiệu logit giữa lớp cần giải thích và
   lớp tham chiếu; có thể tổng hợp nhiều lớp tham chiếu. Trừ các đóng góp
   có dấu trước khi ReLU, không trừ hai heatmap đã ReLU.
   Áp dụng: đối chiếu mỗi quốc gia trong Top-5 với trung bình bốn quốc gia
   còn lại để chọn vùng phân biệt. Đây là áp dụng vào classifier quốc gia,
   không phải kết quả geolocation được bài báo chứng minh.

2. **Zhao et al., Gradient-based Visual Explanation for Transformer-based
   CLIP, ICML 2024; Grad-ECLIP, bản mở rộng 2025/TPAMI 2026.**
   [ICML](https://proceedings.mlr.press/v235/zhao24p.html),
   [bản mở rộng](https://arxiv.org/abs/2502.18816),
   [phần ứng dụng](https://arxiv.org/html/2502.18816v1#S6),
   [code tác giả](https://github.com/Cyang-Zhao/Grad-Eclip).
   Grad-ECLIP thiết kế attribution phù hợp CLIP, có trọng số kênh và không
   gian. Bản mở rộng dùng heatmap để gộp đặc trưng vùng và học căn chỉnh
   vùng–cụm từ, nên XAI có thể là thành phần của phương pháp học thay vì
   chỉ minh họa. Ứng dụng ở đây: một nhánh đọc đặc trưng dense từ value
   path, có residual/MLP/projection nhưng không trộn attention trong nhánh
   đọc phụ; so gộp đồng đều với gộp theo XAI. Không thay forward dự đoán
   gốc. Chúng ta dùng Finer-CAM làm trọng số và nhãn quốc gia, không có
   caption/cụm từ hay hai contrastive loss như paper. Vì vậy chỉ gọi đây
   là **nhánh pooling lấy cảm hứng từ Grad-ECLIP**, không gọi là tái lập
   đầy đủ Grad-ECLIP hoặc tuyên bố đạt hiệu quả giống bài báo.

3. **Bousselham et al., LeGrad, ICCV 2025; preprint 2024.**
   [Trang tác giả](https://walidbousselham.com/LeGrad/),
   [paper](https://arxiv.org/abs/2404.03214),
   [code](https://github.com/WalBouss/LeGrad).
   LeGrad dùng gradient của attention ở nhiều tầng ViT rồi tổng hợp tín
   hiệu giải thích. Đây là cách giải thích được thiết kế cho ViT, không
   phải tên gọi khác của Grad-CAM. Chưa triển khai đầy đủ trong vòng này:
   attention/gradient nhiều tầng ở ảnh 672×294 và ba seed có chi phí lớn.
   Vòng này giữ last-layer Grad-CAM làm đối chứng và Finer-CAM để kiểm tra
   lợi ích của việc đổi mục tiêu giải thích, với encoder không thay đổi.

4. **Li et al., Class-disentangled attribution with gradient guidance for
   CLIP, Journal of King Saud University Computer and Information Sciences,
   01/05/2026.**
   [Paper](https://doi.org/10.1007/s44443-026-00779-3).
   Công trình nhấn mạnh việc tách ngữ nghĩa theo lớp và gradient có thể
   bị các yếu tố nổi bật lấn át. Đây là cảnh báo cần xét trong geolocation:
   cảnh nền có thể chứa thông tin quốc gia, không nên tự động loại bỏ hết
   nền chỉ vì nó không phải vật thể nổi bật. Chưa tái lập CDA-CLIP; giữ
   nguyên nhánh global và rerank cũ, thêm nhánh phụ có hệ số bằng 0 trong
   grid validation để có thể giữ nguyên hệ thống cũ.

## XAI thực sự tác động ở đâu?

Mỗi ảnh train/validation/test đi qua cùng encoder LoRA của seed tương ứng.
Năm quốc gia ứng viên lấy từ global head hiện có. Tính signed Grad-CAM cho
cả năm, rồi tạo hai kiểu map: class-logit thông thường và Finer-CAM với
`logit(c) − mean(logit(other four candidates))`. Tất cả phép chọn vùng chỉ
nhận ảnh và dự đoán; **không dùng quốc gia đúng**, kể cả khi xử lý train.
Không có cơ chế chèn ground truth vào Top-5.

Map loại vị trí patch nằm ở padding và tâm vùng UI đã che. Chuẩn hóa map
từng ứng viên rồi lấy max để giữ bằng chứng của nhiều giả thuyết, hạn chế
chỉ phóng to dấu hiệu ủng hộ Top-1 có thể đang sai. Finer-CAM ở đây giải
thích thành phần global; không gọi nó là giải thích pixel chính xác của
toàn bộ reranker gồm nhiều crop. Việc chọn crop/đặc trưng sau đó là một
thuật toán mới cần được đánh giá riêng.

Chọn bốn crop: hai crop chiếm 45% chiều rộng/cao và hai crop 65%. Xếp hạng
theo mức kích hoạt trung bình, phạt vùng chồng nhau. Crop random dùng đúng
bốn kích thước đó, cùng encoder/canvas 336 và seed cố định. UI che một lần
trên ảnh gốc trước crop; không che lại theo tọa độ của crop. Nhánh dense
so uniform pooling với XAI pooling; nhánh fusion nối hai vector unit-norm
rồi chuẩn hóa để có đối chứng cùng số chiều.

## Các nhánh thí nghiệm (mỗi nhánh ba seed)

| Nhánh | Tác dụng đối chứng |
|---|---|
| reference_6432 | Replay đúng hệ thống job 23357, không huấn luyện lại |
| extra_e2 | Thêm head phụ trên bốn crop cũ: đo lợi ích chỉ do thêm head |
| random4 | Bốn crop random cùng ngân sách/kích thước với XAI |
| gradcam4 | Bốn crop chọn bằng class-logit Grad-CAM |
| finer4 | Bốn crop chọn bằng Finer-CAM Top-5 |
| uniform_dense | Gộp token đồng đều, cùng dense readout |
| xai_dense | Gộp token theo trọng số Finer-CAM |
| random_uniform_fusion | Random crop + uniform dense, đối chứng cùng số chiều |
| finer_xai_fusion | Finer-CAM crop + XAI-weighted dense |

Tổng cộng 24 lượt train head phụ; encoder, global classifier và head crop
cũ giữ nguyên. Nhánh mới cộng residual score vào hệ thống cũ. Train bằng
CE có LA τ=0,5 như đối chứng, 60 epoch. Các logits đầy đủ dùng để train,
nhưng validation/test **khóa đúng năm ứng viên của global gốc**; không để
reranker vô tình thêm quốc gia ngoài Top-5.

Chọn epoch và hệ số residual trên validation mỗi seed, có epoch 0/hệ số 0.
Chọn một nhánh chung theo trung bình Macro-F1 validation ba seed, rồi Top-1,
rồi ưu tiên đối chứng đơn giản hơn khi bằng nhau. Lưu lựa chọn trước khi
đánh giá test. Xuất cả các ablation trên test để phân tích; không đổi cấu
hình triển khai theo cực đại test. Top-5 phải bằng bản cũ vì pool giữ nguyên.

## Kết quả, kiểm tra và chi phí

- Dùng đủ 49.996 ảnh của split cố định: train 34.997, val 7.495, test 7.504.
- Báo đủ Top-1, Top-5, Macro-F1, F1 nhóm 1–19, F1 nhóm 20–99 và độ lệch
  chuẩn ba seed; Macro-F1 tính trên nhãn có ảnh test, vẫn cạnh tranh 124 đầu ra.
- Metric từng lớp, confusion matrix, dự đoán từng ảnh; đếm sửa đúng/đổi sai
  theo nhóm, precision/recall nhóm hiếm. Nhóm 1–19 chỉ 36 ảnh test nên cần
  nhìn độ dao động, không chỉ phần trăm trung bình.
- Xuất 12 ảnh minh họa validation/seed, chọn phân tầng trước khi xem kết quả.
  Diagnostic che một vùng XAI so random có cùng kích thước, mục tiêu margin
  cố định. Diagnostic nhỏ không dùng chọn mô hình, không phải chứng minh nhân quả.
- Kiểm checksum split, ảnh, adapter, cache, head cũ; forward attribution phải
  khớp encoder cũ. Gradient chỉ qua block cuối để giảm bộ nhớ, không cập nhật
  tham số. Cache và head có checkpoint/progress riêng để chạy tiếp khi bị ngắt.
- Kết quả mới nằm trong thư mục riêng. Không thay/ghi đè kết quả job 23357
  hoặc job linear-LA 65542. Chỉ nộp Slurm, không theo dõi tiến trình sau đó.
- Việc này trích lại ảnh/crop toàn bộ ba seed, nặng hơn thử classifier trên
  cache. Một MIG 35 GB, 8 CPU, RAM 32 GB, giới hạn 48 giờ (giới hạn Slurm,
  không phải dự đoán chắc chắn thời gian chạy). Tự kết thúc khi hoàn tất.

Các file chính: `test_mean_std.csv`, `comparison_five_metrics.csv`,
`selected_by_validation.json`, `validation_mean_std.csv`, `paired_changes.csv`,
`tail_precision_recall.csv`, `examples/`, `features/` và `complete.json`.

Lệnh nộp từ máy đã kết nối VPN UIT:

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_xai_rerank.py
```

Không giả định trước XAI sẽ tăng điểm. Bằng chứng cần là hơn random và
extra-E2 cùng điều kiện, và lựa chọn bằng validation giữ được cải thiện test.
