# StreetCLIP trên toàn bộ tập train và xếp hạng lại Top-10

Cấu hình `B1_top10` nhận một ảnh đường phố, xét 124 quốc gia và vùng lãnh thổ, sau đó trả về năm nhãn. Mỗi seed tạo ra một mô hình riêng. [Cấu hình huấn luyện](../configs/full_train.json) và [mã điều phối](../geofusion/full_train.py) xác định các bước dưới đây.

## 1. Ảnh và encoder

- [Che giao diện](../geobaseline/preprocessing.py) trên ảnh gốc trước khi tạo bất kỳ khung nhìn nào.
- **Toàn ảnh** được giữ tỷ lệ, nội suy bicubic và đệm viền thành 672 × 294 pixel. StreetCLIP nội suy positional embedding cho lưới chữ nhật. Tắt resize và center crop mặc định của processor.
- **Bốn crop** có gốc tại các cặp tọa độ chuẩn hóa trong `{0, 0.35} × {0, 0.35}`. Mỗi crop chiếm 65% chiều rộng và 65% chiều cao ảnh gốc, sau đó được đệm thành 336 × 336 pixel. [Mã tạo crop](../geofusion/streetclip_views.py) chỉ che giao diện một lần.
- Dùng cùng vision encoder StreetCLIP ViT-L/14 của từng seed cho mọi khung nhìn. Các vector sau phép chiếu có 768 chiều và được chuẩn hóa L2. Revision và SHA-256 của mô hình gốc nằm trong cấu hình.

## 2. Các giai đoạn học

| Giai đoạn | Tham số được học | Epoch tối đa | Batch | τ | EMA |
|---|---|---:|---:|---:|---:|
| Khởi tạo classifier | Cosine head trên đặc trưng StreetCLIP cố định | 100 | 512 | 1,0 | Tắt |
| Thích nghi encoder | LoRA Q/V và global head | 6 | 8 × 4 | 1,0 | 0,99 |
| Học lại classifier | Global head trên encoder đã gộp LoRA | 100 | 512 | 0,5 | 0,99 |
| Đặc trưng cục bộ | Local head dùng chung cho bốn crop | 60 | 512 | 0,5 | Tắt |
| Đặc trưng dense | Head phụ trên vector trung bình các patch hợp lệ | 60 | 512 | 0,5 | Tắt |

Mỗi seed dùng toàn bộ 34.997 ảnh train. Cấu hình này giữ EMA và bước học lại classifier từ nhánh thí nghiệm LT-Soups. Mỗi seed chỉ có một mô hình, không lấy mẫu con hay trung bình nhiều backbone. Để giữ lịch khởi tạo của thí nghiệm, hai bước đầu dùng seed nội bộ `seed + 142919` sau khi khởi tạo global head bằng seed gốc. Các bước sau khi gộp dùng seed gốc.

Mọi head đều dùng cosine scale 25 và logit adjustment trong hàm mất mát. Tần suất lớp chỉ lấy từ train.

```text
pi[c] = train_count[c] / sum(train_count)
loss  = cross_entropy(logits + tau * log(pi), target)
```

LoRA có rank 8 và alpha 16, gắn vào `q_proj` và `v_proj` của hai block vision cuối. AdamW dùng LR 0,0001 cho LoRA và head, tích lũy gradient qua bốn micro-batch. Khi chỉ học head, LR ban đầu là 0,001. [EMA](../geofusion/ema.py) sao chép tham số sau bước cập nhật thành công đầu tiên, rồi dùng hệ số 0,99. [Quá trình huấn luyện](../geofusion/ema_train.py) dùng trọng số EMA để chấm validation ở các giai đoạn bật EMA.

Chọn checkpoint theo Macro-F1 validation, sau đó xét Top-1. Gộp cập nhật `(alpha / rank) × B @ A` của checkpoint đã chọn vào encoder gốc một lần, đóng băng encoder và học tiếp global head từ trọng số đã chọn. Khi dự đoán, các head trả về logit thô.

## 3. Ba nguồn điểm cho mỗi quốc gia

**G** là điểm từ global head trên toàn ảnh. **L** gộp điểm của bốn crop bằng log-mean-exp riêng cho từng lớp, với nhiệt độ bằng 1. Do đó một crop có thể ảnh hưởng mạnh tới điểm của một nước và ít ảnh hưởng tới nước khác.

```text
L[c] = logsumexp(crop_logits[:, c]) - log(4)
```

**D** dùng [nhánh uniform dense](../geofusion/uniform_dense.py). Từ đầu vào block vision cuối, lấy nhánh value qua `v_proj` và `out_proj`, cộng residual, áp dụng MLP với residual, rồi chiếu từng patch sang không gian 768 chiều. Bỏ token CLS và loại các patch có tâm nằm trong vùng đệm hoặc giao diện. Lấy trung bình đều các patch còn lại, chuẩn hóa L2 và đưa qua head phụ. Khi dự đoán, G và D dùng chung lượt chạy trên toàn ảnh.

Trong lúc học local head, logit huấn luyện là `G + 0.5 L`. Khi học dense head, cố định hai head trước và dùng `G + λ L + 0.5 D`. Hệ số 0,5 trong lúc huấn luyện được thay bằng hệ số chọn trên validation khi suy luận.

## 4. Chọn hệ số và số ứng viên

Thí nghiệm gốc chọn λ rồi β trên validation với tập ứng viên Top-5 của G. Mỗi bước xét các giá trị `{0, 0.125, 0.25, 0.5, 0.75, 1, 1.5}`, ưu tiên Macro-F1, Top-1, hệ số nhỏ hơn rồi epoch sớm hơn. [Hệ số và mã kiểm tra từng cặp checkpoint](../results/full_train_checkpoints.json) được lưu theo seed.

| Seed | λ cho crop | β cho dense |
|---:|---:|---:|
| 406 | 0,5 | 0,75 |
| 407 | 0,75 | 1 |
| 408 | 0,5 | 0,125 |

Sau khi cố định hai hệ số, [thí nghiệm chọn K trên validation](../results/validation_selection.json) so sánh K cố định và K thích nghi qua ba seed. Top-10, Top-20, toàn bộ 124 lớp và cấu hình thích nghi tốt nhất đồng hạng về Macro-F1 và Top-1 trung bình. Top-10 có số ứng viên trung bình nhỏ nhất trong nhóm này. Bản mã nguồn này dùng cố định chính sách đã chọn.

```text
candidates = top10(G)
S[c] = G[c] + λ L[c] + β D[c]    for c in candidates
prediction = top5(S over candidates)
```

[Mã xếp hạng](../geofusion/top10.py) giữ năm ứng viên đầu theo `torch.topk(5)` của thí nghiệm gốc rồi bổ sung năm nhãn theo thứ tự G giảm dần. Khi S bằng nhau, giữ thứ tự ứng viên ban đầu. Các nhãn hạng 6–10 có thể lọt vào năm kết quả cuối. Lệnh `predict` trả điểm S, còn CSV đánh giá lưu softmax có điều kiện trên năm nhãn được trả về.

## 5. Cách tính kết quả

Top-1/3/5 tính trên 7.504 ảnh test. Macro-F1 cho mỗi seed dùng các dự đoán Top-1 trên toàn bộ tập test.

```text
F1[c] = 2 * correct_top1[c] / (test_support[c] + predicted_top1[c])
Macro-F1 = mean(F1[c] for c with test_support[c] > 0)
Weighted-F1 = sum(test_support[c] * F1[c] for supported c) / 7504
```

Trong số 124 nhãn đầu ra, 111 nhãn có ảnh test. Nhóm 1–19 ảnh nguồn có 24 nhãn được chấm trên 36 ảnh test. Nhóm 20–99 có 31 nhãn trên 269 ảnh test. Nhóm được xác định bằng số ảnh duy nhất của từng lớp trong cả bộ dữ liệu. F1 từng lớp được tính trước khi lấy trung bình theo nhóm để giữ cả các dự đoán nhầm đến từ nhóm khác.

[Script kiểm tra](../scripts/verify_results.py) đối chiếu số đếm từng lớp với manifest và tính lại trung bình, độ lệch chuẩn mẫu giữa ba seed. Bước này kiểm tra phép tính trên kết quả đã lưu. Việc tái lập từ ảnh cần dữ liệu gốc và cặp trọng số tương ứng hoặc một lần huấn luyện mới.

Kết quả chỉ mô tả split GeoGuessr này. Chưa kiểm chứng tính độc lập địa lý giữa các nhóm ảnh hoặc mức độ trùng với dữ liệu pretraining của StreetCLIP.
