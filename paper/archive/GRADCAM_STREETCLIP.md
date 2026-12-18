# Grad CAM cho StreetCLIP LoRA 672

Thử trên đúng checkpoint và các ảnh của job occlusion 16968, split mới 7.504 ảnh test.
Seed được chọn bằng validation. Encoder và classifier giữ nguyên trọng số.

- Grad-CAM chuẩn giải thích logit của nhãn được dự đoán đứng đầu.
- Biến thể contrastive giải thích chênh lệch logit giữa nhãn đứng đầu và thứ hai,
  cùng mục tiêu với occlusion. Hai nhãn được cố định theo ảnh gốc.
- Target layer là `vision_model.encoder.layers[-1].layer_norm1`, trước attention cuối.
  Bỏ CLS token rồi đưa 1.008 patch về lưới **21 hàng × 48 cột**.
- Heatmap được nội suy lên canvas 672 × 294, cắt phần padding theo đúng phép
  letterbox rồi đưa về kích thước ảnh nguồn. Không dùng giả định lưới vuông.
- Gradient bật ở đầu vào để giải thích cả mô hình frozen; không có bước optimizer.
  Code kiểm tra gradient patch, dự đoán có khớp output cũ và trọng số không đổi.
- Ảnh gồm input, Grad-CAM chuẩn, Grad-CAM contrastive và occlusion.
  Mỗi CAM dương được chuẩn hóa riêng về 0–1; màu occlusion biểu diễn logit có dấu,
  do đó không so trực tiếp giá trị màu giữa hai phương pháp.
- Lưu PNG, CAM thô NPZ, bằng chứng JSON và bảng tóm tắt riêng. Các ca chọn theo
  kết quả chỉ để phân tích lỗi, không gộp vào trung bình 12 ca chọn phân tầng.

Nộp từ máy cá nhân khi VPN đã kết nối:

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_gradcam.py
```

Deployer tạo source snapshot mới, chạy test và nộp job MIG 35 GB. Nếu occlusion
chưa xong thì đặt phụ thuộc `afterok:16968`; nếu đã có output hoàn tất thì nộp
trực tiếp. Không nộp lại nếu đã có job; xem file deployment trong artifacts.

Giới hạn: heatmap là quy gán cục bộ của mô hình, chưa phải nhận diện vật thể hay
bằng chứng nhân quả. Kiểm tra che ba ô chỉ mang tính mô tả trên tập ảnh minh họa.

Tài liệu: [Grad-CAM, ICCV 2017](https://arxiv.org/abs/1610.02391),
[hướng dẫn áp dụng Grad-CAM cho ViT](https://jacobgil.github.io/pytorch-gradcam-book/vision_transformers.html).
