# LoRA 672 + Linear LA + rerank theo ứng viên

Mục tiêu: so sánh với job 23357 (Macro-F1 64,32%) trên cùng split mới,
34.997 train / 7.495 validation / 7.504 test, đủ 124 đầu ra.

- Encoder LoRA theo seed 406/407/408 và embedding global 672×294, bốn crop E2
  336×336 được giữ nguyên, đọc từ cache đã kiểm chứng của job 23357.
- Global classifier là linear LA đã train ở job 26051. Thử τ=0,25/0,5/0,75/1.
  Không chọn τ theo các điểm test đã công bố.
- Giữ local cosine head, classwise log-mean-exp pooling và lịch train của
  rerank cũ (60 epoch). Mỗi cấu hình dùng cùng τ cho loss local và global.
  Loss local: CE(global_logits + 0,5×local_logits + τ×log(prior_train)).
  Global head và encoder đóng băng. Suy luận không cộng prior lần thứ hai.
- Tổng cộng 12 lượt train local head (4 τ × 3 seed). Mỗi lượt chọn epoch và
  λ theo Macro-F1 validation, rồi Top-1, λ nhỏ hơn, epoch sớm hơn; λ=0 được
  giữ làm đối chứng để có thể không áp rerank nếu validation không cải thiện.
- Chọn một τ chung cho ba seed bằng trung bình Macro-F1 validation của toàn
  hệ thống rerank, rồi Top-1, rồi τ nhỏ hơn. Global-only cũng chọn τ riêng từ
  validation để so sánh công bằng. Lưu lựa chọn trước khi đánh giá test.
- Test chỉ đánh giá các cấu hình được chọn: global-only, global ở cùng τ
  của rerank, và hệ thống rerank. Tái dựng dự đoán job 23357 để đối chiếu.
  Có thể có hai hàng global giống nhau nếu hai lựa chọn τ trùng nhau.
- Rerank chỉ đổi thứ tự trong Top-5 của global head tương ứng nên Top-5
  không đổi so với global ở cùng τ. Top-5 có thể khác job 23357 vì global
  classifier khác; không tuyên bố Top-5 cố định giữa các mô hình khác nhau.
- Kiểm hash adapter, embedding, thứ tự ảnh, head và split; replay dự đoán
  validation/test; kiểm tra đầu vào không đổi sau khi hoàn tất.

Kết quả riêng: `test_mean_std.csv` đủ Top-1, Top-5, Macro-F1, F1 nhóm 1–19,
F1 nhóm 20–99 và độ lệch chuẩn; `comparison_five_metrics.csv` so với global
và bản 64,32%; `paired_changes.csv` đếm sửa đúng/đổi sai theo nhóm;
`tail_precision_recall.csv` giải thích đánh đổi precision/recall ở lớp hiếm.
Mỗi seed còn có dự đoán, confusion matrix và metric từng lớp.

Nộp một job riêng, cache chỉ đọc, tất cả ghi trong DinhThienPhuc:

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_linear_la_rerank.py
```

MIG 2g.35gb, 4 CPU, 16 GB RAM, giới hạn 4 giờ; chưa có GPU thì Slurm xếp hàng.
Có last.pt/best.pt cho local head; chạy lại cùng job script và cùng output
sẽ tiếp tục từ checkpoint khi fingerprint còn đúng. Không nộp hai job cùng
output. Giữ nguyên mọi kết quả cũ.

XAI hiện là phân tích sau dự đoán, không tham gia chọn crop, học feature,
chọn τ hay rerank. Vì vậy không gán mức tăng điểm nào cho XAI. Hình giải
thích có ích để kiểm tra phụ thuộc vào giao diện/chi tiết nhiễu và minh họa
thành công, thất bại; heatmap đơn lẻ không chứng minh mô hình đúng hoặc nhân quả.
