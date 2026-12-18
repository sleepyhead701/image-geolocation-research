# Kết quả job 23357 LoRA 672 kết hợp rerank theo ứng viên

Job phucdt_lora_rerank hoàn tất COMPLETED, exit 0:0, sau 03:07:37.
MIG H200 2g.35gb. Ba seed 406, 407, 408. Cùng split mới 34.997 train,
7.495 validation, 7.504 test; đủ 124 đầu ra và 111 nhãn có ảnh test.

Encoder LoRA và global head giữ nguyên. Ảnh global 672 × 294 và bốn crop E2
336 × 336 dùng cùng encoder adapted theo seed. Chỉ local cosine head được học.
Checkpoint epoch và lambda của rerank được chọn bằng validation Macro-F1.

## Đủ năm chỉ số

Các giá trị là trung bình ba seed. Chênh lệch tính từ số đầy đủ trước làm tròn.

| Chỉ số | LoRA 672 gốc (%) | LoRA và rerank (%) | Thay đổi điểm phần trăm |
|---|---:|---:|---:|
| Top-1 | 86,48 | 87,08 | +0,60 |
| Top-5 | 97,88 | 97,88 | +0,00 |
| Macro-F1 | 62,09 | 64,32 | +2,23 |
| Macro-F1 nhóm 1–19 | 37,63 | 41,21 | +3,58 |
| Macro-F1 nhóm 20–99 | 57,64 | 61,33 | +3,68 |

Macro-F1 tăng ở cả ba seed: khoảng +2,37 / +2,41 / +1,89 điểm. Top-1 tăng
ròng 56 / 36 / 43 ảnh đúng. Top-5 giữ nguyên vì tập năm ứng viên cố định theo
global LoRA; rerank chỉ sắp xếp lại và không đưa thêm nhãn mới vào tập đó.

## Các lớp ít ảnh

Nhóm 20–99 có 269 ảnh test thuộc 31 nhãn. Macro-F1 tăng 57,64% lên 61,33%,
tăng 3,68 điểm; 21 nhãn tăng F1, chín nhãn giảm, một nhãn giữ nguyên. Số ảnh
đúng ròng tăng 6 / 5 / 6 qua ba seed. Đây là cải thiện cả F1 và accuracy nhóm.

Nhóm 1–19 chỉ có 36 ảnh test thuộc 24 nhãn. Macro-F1 tăng 37,63% lên 41,21%,
tăng 3,58 điểm. Tuy nhiên, accuracy nhóm giảm từ 58,33% xuống 52,78%: mỗi seed
giảm từ 21 xuống 19 ảnh đúng. Không nên gọi đây là cải thiện đồng thời mọi chỉ số.

Macro-precision trên 24 nhãn hiếm tăng trung bình 34,75% lên 43,17%, còn
macro-recall giảm 47,92% xuống 43,75%. Số ảnh được gán vào 37 lớp hiếm giảm
trung bình từ 43 xuống 29,33; true positive từ 21 xuống 19, false positive từ
22 xuống 10,33. Mô hình ít gán nhầm ảnh của lớp khác vào các lớp hiếm hơn, nhờ
đó F1 có thể tăng dù bỏ lỡ thêm ảnh hiếm thật. Các trung bình không nguyên là
trung bình số đếm của ba seed, không phải số ảnh của một seed.

Trong 24 nhãn hiếm có test: sáu nhãn tăng F1, ba nhãn giảm và 15 nhãn giữ nguyên.
Greenland, Vietnam, Madagascar, China và Guam là các ví dụ tăng; Andorra,
Jersey và Isle of Man giảm. Mỗi nhãn có rất ít ảnh nên cần xem từng mẫu và
kiểm chứng thêm trên ảnh độc lập, không chỉ nhìn trung bình nhóm.

## Lựa chọn theo validation

| Seed | Epoch | Lambda | Macro-F1 validation (%) |
|---|---:|---:|---:|
| 406 | 55 | 0.75 | 68,56 |
| 407 | 24 | 0.5 | 68,73 |
| 408 | 23 | 0.5 | 68,84 |

## Kiểm chứng và cách dùng kết quả

Đã xác nhận baseline tái hiện đúng dự đoán Top-1, tập Top-5 và đủ năm chỉ số
trên validation/test ở cả ba seed. Checkpoint LoRA gốc không đổi; tập ứng viên
Top-5 của rerank giữ nguyên. Các giá trị trung bình và độ lệch chuẩn đã được
tính lại độc lập từ metric từng seed; số ảnh đúng ròng khớp paired_changes.csv.
37 tệp kết quả được tải về và kiểm tra SHA256.

So với các cấu hình đã tổng hợp trước job này, bản mới có điểm trung bình cao
nhất về Top-1, Macro-F1, F1 nhóm 1–19 và F1 nhóm 20–99. Top-5 97,88% vẫn thấp
hơn cực đại cũ 98,06% của classifier cosine LA tau=0,25 ở 672. Phát biểu này là
mô tả các thí nghiệm đã chạy trên cùng test, không phải kiểm chứng trên test mới.

Nếu ưu tiên Macro-F1 toàn tập, bản kết hợp đang là lựa chọn chính tốt hơn.
Nếu ưu tiên số ảnh hiếm đoán đúng hoặc recall, cần giữ LoRA gốc làm đối chứng
vì rerank hiện làm giảm accuracy của nhóm cực hiếm. Chưa nên chốt một cơ chế
riêng cho lớp hiếm chỉ từ 36 ảnh test. Mọi chỉnh sửa tiếp theo cần chọn bằng
validation và kiểm chứng trên dữ liệu độc lập.

Các tệp chính: comparison_five_metrics.csv, test_mean_std.csv,
five_metrics_per_seed.csv, paired_changes.csv, selected_by_validation.csv,
rare_precision_recall_diagnostic.csv và per_class_changes_three_seeds.csv.
Đây là một thí nghiệm phân loại có thay đổi đầu ra, độc lập với các job XAI.
