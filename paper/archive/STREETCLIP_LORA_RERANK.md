# LoRA 672 kết hợp rerank theo ứng viên

Một job MIG H200 2g.35gb riêng, ba seed 406/407/408. Giữ đúng split mới:
34.997 train, 7.495 validation, 7.504 test, đủ 124 đầu ra và 49.996 ảnh duy nhất.

- Nạp `best.pt` LoRA 672 của từng seed từ suite `streetclip_extensions_20261112_141508/adapt_selected`.
- Encoder LoRA và global head giữ cố định. Cả global 672 × 294 và bốn crop E2
  336 × 336 dùng đúng encoder LoRA của seed đó. Không dùng nhầm cache encoder frozen.
- Che giao diện trên ảnh gốc trước khi cắt bốn crop 65% chiều rộng và chiều cao,
  chồng lấn 30%. Không che lại theo tọa độ crop. Mỗi embedding chuẩn hóa L2.
- Chỉ train cosine head cục bộ, gộp điểm bốn crop theo từng ứng viên bằng
  log-mean-exp, temperature 1. Loss là CE có logit adjustment τ=0,5 trên đủ 124
  lớp, với điểm global + 0,5 × local. Ngân sách 60 epoch, batch 512, AdamW LR
  0,001, weight decay 0,0001, cosine scheduler về 1e-5.
- Chọn epoch và λ bằng Macro-F1 validation, rồi Top-1, λ nhỏ hơn và epoch sớm
  hơn. Lưới λ: 0 / 0,125 / 0,25 / 0,5 / 0,75 / 1 / 1,5. Có đối chứng epoch 0,
  λ=0. Không dùng test để chọn cấu hình.
- Test so LoRA global gốc và LoRA + rerank theo ứng viên trên cùng năm ứng viên.
  Vì vậy **Top-5 giữ nguyên**. Báo Top-1, Top-5, Macro-F1, Macro-F1 nhóm 1–19,
  Macro-F1 nhóm 20–99, cùng trung bình và độ lệch chuẩn mẫu qua ba seed.

Cache riêng theo seed và hash checkpoint, có global.npy, crops.npy và tiến độ
ghi nguyên tử sau khi cả hai mảng đã flush. Có thể tiếp tục trích đặc trưng khi
gián đoạn. Head có best.pt và last.pt chứa optimizer, scheduler, lịch sử và epoch.
Không ghi vào thư mục checkpoint, cache hay kết quả cũ.

Kiểm tra gồm hash dữ liệu/mô hình, crop chỉ che UI một lần, đúng thứ tự ảnh,
resume cache và optimizer, cố định candidate Top-5 và λ=0 giữ nguyên thứ tự.
Mỗi seed kiểm tra trực tiếp forward trên GPU trước khi trích toàn bộ ảnh; baseline
validation/test phải tái hiện dự đoán và đủ năm chỉ số trước khi xuất đối chứng.

Các tệp kết quả chính trong output mới:

- `test_mean_std.csv`: hai hệ thống, đủ chỉ số tổng thể và theo nhóm lớp.
- `comparison_five_metrics.csv`: đủ năm chỉ số và chênh lệch điểm phần trăm.
- `paired_changes.csv`: số ca sai thành đúng, đúng thành sai theo seed và nhóm.
- `selected_by_validation.csv`: epoch và λ được chọn.
- `seed_*/lora_global/test` và `seed_*/lora_classwise_rerank/test`: dự đoán, metric
  từng lớp và confusion matrix. Điểm xác suất là softmax trong năm ứng viên.
- `features/seed_*`: cache adapted theo seed. Tổng kích thước đặc trưng khoảng
  2,3 GB cho ba seed, chưa tính checkpoint và các báo cáo.

Nộp từ máy cá nhân đã kết nối VPN:

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_lora_rerank.py
```

Deployer tạo snapshot có kiểm tra SHA256, chạy test, kiểm tra checkpoint bằng CPU
và Slurm resource preflight trước khi nộp. ID, đường dẫn source/output/log được lưu
trong `artifacts/streetclip_lora_rerank_<thời gian>.deployment.json`.
