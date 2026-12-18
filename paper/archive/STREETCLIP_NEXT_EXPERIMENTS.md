# Các thí nghiệm StreetCLIP tiếp theo

Cùng 124 nhãn, ba seed 406/407/408 và split đã gom ảnh gần trùng: 34.997 train, 7.495 validation, 7.504 test. Workspace HPC hiện tại là `/datastore/binhvp/DinhThienPhuc`.

| Stage / job riêng | Thay đổi và đối chứng |
|---|---|
| `classifier504` | Embedding 504 × 224 đã cache. So cosine CE; cosine + LA với τ = 0,25 / 0,5 / 0,75 / 1; linear CE lấy mẫu tự nhiên và linear cRT lấy mẫu đều theo lớp. |
| `resolution672` | Trích đủ embedding 672 × 294, chạy cùng bảy cấu hình classifier. Đo tốc độ và VRAM với cùng 32 ảnh validation, batch 4 ở cả hai kích thước. |
| `adapt504` | Bắt đầu từ checkpoint chữ nhật gốc. So giữ checkpoint, huấn luyện tiếp head, và LoRA + head. |
| `adapt_selected` | Đợi hai job đầu thành công. Chọn kích thước và classifier theo Macro-F1 validation trung bình ba seed, rồi so giữ checkpoint / tiếp tục head / LoRA + head. |

Classifier có ngân sách cố định 100 epoch cho cả bảy cấu hình. Vì vậy τ = 0,5 cũng được huấn luyện lại với ngân sách này. Adaptation dùng 6 epoch, effective batch 32, LR head và LoRA đều 1e-4. LoRA rank 8, alpha 16 trên Q/V của hai block cuối; các trọng số pretrained còn lại cố định. Checkpoint epoch 0 được đưa vào lựa chọn validation cùng các epoch đã train.

Tổng cộng 42 lượt train classifier và 12 lượt train adaptation/đối chứng. Mỗi stage lưu riêng `test_mean_std.csv`, checkpoint và log. Adaptation còn có `paired_changes.csv`; resolution có `benchmark.json`. Macro-F1 báo riêng các nhóm 1–19, 20–99, 100–499 và 500+ ảnh/lớp.

Kiểm tra trước khi nộp gồm hash dữ liệu/cache/checkpoint; LoRA khởi tạo bằng đầu ra gốc và chỉ cập nhật adapter; chọn cấu hình bằng validation; gradient accumulation ở batch cuối; resume optimizer/scheduler. Mỗi job LoRA tự kiểm tra backward FP16 trên GPU với batch 8 trước khi train đầy đủ.

ID và đường dẫn log/output được ghi trong `artifacts/streetclip_extensions_deployment.json`. Sau khi nộp, Slurm quản lý hàng đợi và dependency.
