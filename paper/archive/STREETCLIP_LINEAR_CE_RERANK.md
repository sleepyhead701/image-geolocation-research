# Linear CE + rerank theo ứng viên

Thử nghiệm ngày 30/11/2026 theo yêu cầu của người dùng. Global head là Linear CE
tau=0 đã học trong job 26051; encoder LoRA 672×294 và cache bốn crop E2 được
giữ cố định theo đúng seed 406/407/408. Encoder này vốn được học ở nhánh cosine
LA trước đó; đây là đối chứng thay global head và học reranker, không phải học
lại một encoder LoRA độc lập bằng CE.

- Chỉ học ba local cosine head, mỗi seed 60 epoch. Giữ classwise log-mean-exp
  temperature 1, bốn crop 65%, batch 512, AdamW LR 0,001, weight decay 0,0001,
  cosine scheduler về 1e-5 như job 23357.
- Loss local là `CE(global_linear_ce_logits + 0.5 * local_logits, y)`.
  Dùng trainer chung với tau=0, tương đương chính xác CE thường; có kiểm tra
  giá trị loss và gradient. Global linear head và LoRA không được cập nhật.
- Chọn epoch và lambda riêng từng seed bằng validation Macro-F1, rồi Top-1,
  lambda nhỏ hơn và epoch sớm hơn. Lưới lambda là 0 / 0,125 / 0,25 / 0,5 /
  0,75 / 1 / 1,5; có đối chứng epoch0/lambda0.
- Khóa lựa chọn của cả ba seed trước khi chấm test. Không sweep tau, không dùng
  nhãn test để chọn cấu hình. Split giữ 34.997 train / 7.495 val / 7.504 test,
  124 đầu ra. Top-5 bằng đúng Linear CE global trước rerank.
- Báo năm metric, mean/sample SD, precision/recall nhóm hiếm, số ca sửa đúng và
  đổi sai. Đối chứng gồm Linear CE global, cosine LA rerank job23357 và linear
  LA rerank job65542. Mỗi reference được dựng lại từ predictions đã lưu.
- Hash checkpoint/cache/manifest trước và sau run; kiểm tra replay global
  validation/test. Output, log và source snapshot mới, không ghi vào run cũ.

Nộp một job MIG H200 35GB, ba seed tuần tự:

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_linear_ce_rerank.py
```

Deployer kiểm tra snapshot, unit/integration/resume tests, checkpoint và cache
thật trên CPU, Bash syntax, Slurm resource preflight rồi nộp job với Nice=1000.
Biên nhận lưu ở `artifacts/streetclip_linear_ce_rerank_<timestamp>.deployment.json`.
Giới hạn 4 giờ, 4 CPU, 16GB RAM host; không cần tải backbone hoặc ảnh lại.

Các kết quả chính: `selected_by_validation.csv`, `test_mean_std.csv`,
`comparison_five_metrics.csv`, `paired_changes.csv`, `tail_precision_recall.csv`,
`complete.json`, cùng checkpoint và dự đoán từng seed. Có resume optimizer,
scheduler, lịch sử và epoch; chỉ resume khi job cũ đã dừng, không chạy đồng thời
hai tiến trình trên cùng output. Sau khi nộp thành công không tự theo dõi liên tục.
