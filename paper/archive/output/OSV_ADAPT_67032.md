# Biên nhận fine-tune OSV — array 67032

**Cập nhật 20/11/2026:** chuỗi này đã được thay thế. Job 67030 lỗi vì kiểm tra nhầm số dòng CSV (gồm header) với số bản ghi ảnh; 67032 và 67034 bị hủy theo dependency. Đã sửa để đếm bản ghi thực tế, vẫn kiểm tra SHA-256 toàn bộ metadata, và kiểm tra giới hạn QoS trước khi nộp. Job mới: **76221 → 76223 (ba seed) → 76225**; train vẫn chờ thêm baseline **66808**. RAM bước chuẩn bị là **64 GB**. Output mới: `/datastore/binhvp/DinhThienPhuc/runs/osv_adapt_20261120_131408`. Bản cũ được giữ nguyên; biên nhận cũ lưu ở `artifacts/osv_adapt_deployment_20261119_220955.json`, bản mới ở `artifacts/osv_adapt_deployment.json`.

Đã nộp ngày 19/11/2026. Slurm tiếp nhận đủ ba bước; không theo dõi tiến trình sau khi nộp.

| Job | Nội dung | Phụ thuộc |
| --- | --- | --- |
| 67030 | Lấy mẫu cân bằng, tải ảnh và lọc trùng/chia theo địa điểm; CPU, 64 GB RAM | Không |
| 67032_0, 67032_1, 67032_2 | Fine-tune + rerank + đánh giá, seed 406/407/408; một MIG 35 GB tại một thời điểm | 67030 và baseline OSV 66808 thành công |
| 67034 | Tổng hợp trung bình/độ lệch chuẩn và chênh lệch năm chỉ số | Cả ba task 67032 thành công |

Job chuẩn bị OSV test cũ 66091 hết RAM, khiến 66206 bị hủy theo dependency. Đã thay bằng **66806** (CPU 64 GB, thumbnail nén không mất thông tin, giữ nguyên ngưỡng lọc) và baseline eval **66808**. Không sửa/ghi đè run cũ.

Thiết kế: tối đa 1.000 OSV train + 150 validation/quốc gia; giữ đủ 124 đầu ra; replay 34.997 ảnh train cũ. Chia validation bằng ô địa lý và sequence, vùng đệm 1 km. Chọn checkpoint/λ chỉ trên validation OSV; đánh giá OSV test đóng băng và 7.504 ảnh test cũ. Xem chi tiết trong `OSV_ADAPT_FINETUNE.md`.

Kết quả sẽ lưu tại:

```text
/datastore/binhvp/DinhThienPhuc/runs/osv_adapt_20261119_220955
```

- `test_mean_std.csv`: global/rerank trên hai tập test, đủ Top-1, Top-5, Macro-F1 và Macro-F1 hai nhóm ít ảnh.
- `comparison_five_metrics.csv`: so với bản 64,32% trên test cũ và baseline chưa fine-tune trên cùng OSV test.
- `seed_406`, `seed_407`, `seed_408`: checkpoint, lịch sử validation, lựa chọn mô hình trước test, dự đoán và báo cáo từng lớp.
- Số ảnh và độ phủ quốc gia thực tế sau lọc: `../osv_adapt_prepare_20261119_220955/complete.json`.

Kiểm tra thủ công khi cần:

```bash
squeue -j 67030,67032,67034
sacct -j 67030,67032,67034 --format=JobID,State,Elapsed,ExitCode
tail -F /datastore/binhvp/DinhThienPhuc/logs/osv_adapt_train_20261119_220955_67032_0.out
```

Đã kiểm tra: 19 test trên máy, 11 test trên môi trường HPC; SHA-256 metadata, provenance ba checkpoint nguồn, cú pháp shell và `sbatch --test-only`. Các ID nộp thực tế nằm trong `artifacts/osv_adapt_deployment.json`.
