# Linear CE kết hợp logit adjustment

Linear là classifier z = Wf + b. Cross-entropy là loss; logit adjustment (LA)
điều chỉnh logits trước khi tính cross-entropy:

`loss = CE(z + tau * log(prior_train), y)`

Khi suy luận dùng logits z gốc. Không cộng thêm CE một lần nữa, không điều chỉnh
prior hai lần. Đây là Linear classifier được huấn luyện bằng prior-adjusted CE.

## Đối chứng

- Hai nguồn embedding global 672 × 294: StreetCLIP frozen và StreetCLIP LoRA
  theo từng seed 406/407/408. Chỉ đọc cache đã xác minh; không trích ảnh lại.
- Năm head: Linear CE thường (tau=0), Linear LA tau=0,25 / 0,5 / 0,75 / 1.
  Tổng cộng 30 lượt train head. Encoder và adapter LoRA giữ nguyên.
- Giữ cùng khởi tạo theo seed, lấy mẫu tự nhiên có hoàn lại, LR linear 0,003,
  AdamW weight decay 0,0001, batch 512 và ngân sách 100 epoch, patience 101.
  Các tham số lấy từ checkpoint Linear CE 672 gốc để đối chứng cùng điều kiện.
- Mỗi head chọn epoch sớm nhất đạt Macro-F1 validation cao nhất. Tau được chọn
  theo trung bình Macro-F1 validation ba seed, rồi Top-1, rồi tau nhỏ hơn.
- Giữ split 34.997 train / 7.495 validation / 7.504 test, đủ 124 đầu ra.
  Mỗi lớp có prior tính riêng từ train. Không dùng test để chọn epoch hay tau.

## Phạm vi thay đổi

Thí nghiệm này thay global classifier bằng Linear CE hoặc Linear LA, không
huấn luyện thêm encoder và chưa thay local head trong rerank. Kết quả của job
LoRA + rerank 23357 giữ nguyên và được lưu làm tham chiếu độc lập.

LoRA embedding có copy riêng trong input_views để dùng chuẩn giao diện head
trainer. Cache ghi rõ seed, hash adapter, hash matrix và manifest. Checkpoint
head cũng ghi feature_family và hash adapter tương ứng để tránh dùng nhầm.
Đầu vào cũ được kiểm tra hash trước và sau thí nghiệm.

## Kết quả xuất riêng

- test_mean_std.csv: đủ năm chỉ số và độ lệch chuẩn của từng cấu hình.
- comparison_vs_linear_ce.csv: thay đổi so với CE thường trên cùng encoder.
- tail_precision_recall.csv: precision, recall và accuracy của hai nhóm ít ảnh.
- selected_by_validation.json: tau được chọn bằng validation cho từng encoder.
- frozen_ce_reproduction.csv: đối chiếu CE mới với CE gốc cùng protocol.
- prior_reference_results.csv: tham chiếu Linear CE frozen, cosine LA LoRA
  và LoRA kết hợp rerank đã có trước thí nghiệm này.
- Mỗi head/seed có best.pt, last.pt, history, validation và kết quả test,
  gồm metric từng lớp, confusion matrix và dự đoán từng ảnh.

Nộp từ máy cá nhân đã kết nối VPN:

```powershell
& .venv/Scripts/python.exe hpc/deploy_streetclip_linear_la.py
```

Deployer chạy test loss/gradient, cache seed/provenance và resume head trước
khi kiểm tra Slurm và nộp một job MIG 35 GB riêng. ID và đường dẫn output/log
được ghi trong artifacts/streetclip_linear_la_<thời gian>.deployment.json.
