# Cấu hình tham chiếu

## Encoder và đầu vào

StreetCLIP vision tower CLIP ViT-L/14, embedding 768 chiều, pretrained revision cố định.
Mask giao diện được định nghĩa trong `geobaseline/preprocessing.py`.
Global: resize giữ tỷ lệ, Bicubic, letterbox **672 × 294**.
Processor tắt resize và center crop mặc định; positional embedding được nội suy cho global hình chữ nhật.
Global và local embedding đều chuẩn hóa L2.

Crop: các gốc tọa độ chuẩn hóa (x,y) trong {(0,0),(0.35,0),(0,0.35),(0.35,0.35)}.
Mỗi crop rộng/cao 0.65 kích thước ảnh gốc. Mask được áp dụng trên ảnh gốc trước khi cắt.
Mỗi crop letterbox thành 336 × 336.

## Warm-up head

Cosine classifier, scale 25, 124 đầu ra.
CE với logit adjustment τ=0.5:

```text
pi[c] = train_count[c] / sum(train_count)
loss = cross_entropy(raw_logits + tau * log(pi), target)
```

Train shuffle tự nhiên; batch 512; AdamW LR 0.001; weight decay 0.0001.
100 epoch, cosine LR schedule về 0.00001.
Chọn checkpoint bằng validation Macro‑F1.
Inference sử dụng raw logits.

## Fine-tune LoRA global

LoRA rank=8, alpha=16, q_proj/v_proj trên 2 vision block cuối.
LoRA B khởi tạo zero; backbone frozen. Chỉ LoRA và global head được cập nhật.
6 epoch; micro batch 8; effective batch 32; head LR và LoRA LR cùng 0.0001.
Weight decay head=0.0001, LoRA=0.
τ=0.5; gradient clipping 5; AMP FP16 + GradScaler; cosine LR về 0.000001.
Có đối chứng checkpoint epoch 0 trước fine-tune.
Checkpoint best chọn theo validation Macro‑F1; last có optimizer/scheduler/scaler và offset để resume.

## Local head và rerank

Encoder LoRA và global head được chốt trước khi train local head.
Cùng encoder của mỗi seed trích cả global và crop; cache được ràng buộc với hash checkpoint.
Local head là cosine scale 25.

```text
local_score[c] = logsumexp(crop_logits[:, c]) - log(4)
train_logits[c] = global_logits[c] + 0.5 * local_score[c]
loss = cross_entropy(train_logits + 0.5 * log(pi), target)
```

60 epoch; batch 512; AdamW LR 0.001; weight decay 0.0001; cosine LR về 0.00001.
Validation chọn λ trong {0,0.125,0.25,0.5,0.75,1,1.5}.
Quy tắc chọn: Macro‑F1, Top‑1, λ nhỏ hơn, rồi epoch sớm hơn; có epoch 0 / λ=0.

Ở test, chỉ cộng điểm local vào đúng năm ứng viên global:

```text
score[candidate] = global_logit[candidate] + lambda * local_score[candidate]
```

Sắp lại thứ tự năm ứng viên. Không đưa một nhãn ngoài tập này vào Top‑5.
Score được export dưới dạng softmax có điều kiện trong năm ứng viên khi xuất báo cáo;
CLI predict trả logit kết hợp chưa hiệu chỉnh.

## Đánh giá

Split cố định 49.996 ảnh duy nhất, 34.997 / 7.495 / 7.504.
Top‑1 và Top‑5 tính trên ảnh. F1 từng lớp từ confusion matrix toàn test:

```text
F1[c] = 2*TP[c] / (2*TP[c] + FP[c] + FN[c])
Macro-F1 = mean(F1[c] for classes with test_support[c] > 0)
```

Đầu ra vẫn có 124 nhãn; Macro‑F1 trung bình trên 111 nhãn có test.
Nhóm 1–19 có 24 nhãn được chấm trên 36 ảnh test; nhóm 20–99 có 31 nhãn trên 269 ảnh test.
Ngưỡng nhóm dựa trên tổng số ảnh duy nhất của lớp trong dataset.
Tính F1 toàn test rồi lấy trung bình trong nhóm để giữ false positive từ các nhóm khác.
Ba seed dùng cùng split. Báo trung bình và độ lệch chuẩn mẫu qua seed.

Kết quả hiện tại là số đo trong bộ GeoGuessr này. Overlap với dữ liệu pretraining StreetCLIP
và tính độc lập địa lý giữa các nhóm chưa được xác minh.
