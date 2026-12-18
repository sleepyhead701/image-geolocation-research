# Nộp job toàn hệ thống trên GPU MIG 35 GB

Script đã chuẩn bị: `/datastore/binhvp/phucdt/projects/geoguessr/hpc/train_full_35gb.sbatch`.
Tài nguyên: **1 MIG `2g.35gb`, partition `normal`, 8 CPU, 32 GB RAM**, thời gian tối
đa **71 giờ**. Job kết thúc khi pipeline hoàn tất hoặc chạm giới hạn thời gian.
File này gọi pipeline đầy đủ đã có; phần cấp phát được Slurm đọc từ header 35 GB.

## 1. Mở terminal trên HPC

Trong cửa sổ VS Code **HPC phucdt**, chọn **Terminal -> New Terminal**. Nếu dùng
PowerShell cục bộ, SSH vào HPC trước. Các lệnh bên dưới chạy trong shell Linux
trên HPC.

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
```

## 2. Nộp một job và lưu mã job

```bash
GEO_JOB_ID=$(sbatch --parsable projects/geoguessr/hpc/train_full_35gb.sbatch) &&
printf '%s\n' "$GEO_JOB_ID" | tee logs/fusion35_job_id.txt
```

Lệnh in JOB_ID mới; giữ mã này để xem trạng thái và log. Nếu `sbatch` báo lỗi,
đọc thông báo lỗi trước khi tiếp tục. Job `10009` trước đây đã hủy; lần chạy mới
có mã mới.

`sbatch` trả mã ngay khi Slurm nhận job. Việc bắt đầu phụ thuộc lịch cấp phát GPU,
CPU/RAM, reservation và giới hạn tài khoản dùng chung. Mỗi thời điểm nộp một job
cho output `runs/fusion_v1`; các lần theo dõi dùng lại JOB_ID đã lưu.

## 3. Xem hàng đợi

```bash
squeue -j "$GEO_JOB_ID" -o '%.12i %.12P %.12T %.12M %R'
```

Hoặc theo dõi tự động:

```bash
watch -n 10 "squeue -j $GEO_JOB_ID -o '%.12i %.12P %.12T %.12M %R'"
```

- `PENDING`: đang chờ; cột cuối là lý do, ví dụ `Resources`, `Priority` hoặc
  `AssocGrpJobsLimit` (tài khoản dùng chung đạt giới hạn 3 job đang chạy).
- `RUNNING`: đã được cấp tài nguyên và bắt đầu pipeline.
- Khi job kết thúc, `squeue` thường chỉ còn header; dùng `sacct` ở mục 5.

Nhấn **Ctrl+C** để thoát `watch`, rồi thực hiện các lệnh tiếp theo.

## 4. Xem log khi RUNNING

```bash
tail -n 50 -F \
  "/datastore/binhvp/phucdt/logs/geofusion_${GEO_JOB_ID}.out" \
  "/datastore/binhvp/phucdt/logs/geofusion_${GEO_JOB_ID}.err"
```

`.out` chứa thông tin môi trường, loss/metrics và các giai đoạn pipeline; `.err`
cũng chứa progress bar của YOLO bên cạnh thông báo lỗi nếu có. Khi còn PENDING,
Slurm có thể chưa tạo các file log. Đợi RUNNING để xem, hoặc dùng `tail -F` chờ
file xuất hiện.

**Ctrl+C khi xem log chỉ thoát trình xem.** Job Slurm tiếp tục trên server khi
bạn đóng terminal, tắt VS Code, mất VPN hoặc tắt máy cá nhân sau khi nộp thành công.

Pipeline lần lượt chạy:

1. Kiểm tra CUDA/GPU và dữ liệu.
2. Fine-tune YOLO11n trên GTSDB, tối đa **80 epoch**, patience **15**, chọn best
   theo validation detector.
3. Cache box biển báo và đặc trưng OpenCV trên ảnh quốc gia.
4. Train EfficientNet-B0 + encoder crop MobileNetV3-small + road MLP + fusion,
   tối đa **30 epoch**, early stopping **5 epoch** theo validation Macro-F1.
5. Đánh giá checkpoint tốt nhất trên test và xuất demo.

Vì có giai đoạn detector trước, log ban đầu hiển thị YOLO thay vì ngay lập tức
hiển thị `Fusion epoch 1/30`.

## 5. Kiểm tra kết thúc và kết quả

```bash
sacct -j "$GEO_JOB_ID" --format=JobID,JobName,State,Elapsed,ExitCode
```

- `COMPLETED`, exit code `0:0`: script hoàn tất.
- `FAILED`, `OUT_OF_MEMORY`, `TIMEOUT`, `CANCELLED`: kiểm tra log `.out` và `.err`
  của đúng JOB_ID để biết giai đoạn dừng.

Sau khi pipeline hoàn tất:

```bash
cat /datastore/binhvp/phucdt/runs/fusion_v1/test/metrics.json
```

Đầu ra chính:

| Nội dung | Đường dẫn dưới `/datastore/binhvp/phucdt/` |
|---|---|
| Detector tốt nhất | `runs/sign_detector/weights/best.pt` |
| Fusion tốt nhất | `runs/fusion_v1/best.pt` |
| Fusion để resume | `runs/fusion_v1/last.pt` |
| Lịch sử train | `runs/fusion_v1/history.csv` |
| Metrics, confusion, dự đoán test | `runs/fusion_v1/test/` |
| Hình minh họa và top-5 | `runs/fusion_v1/demo/` |

## 6. Mở terminal mới để theo dõi tiếp

Khôi phục JOB_ID từ file đã lưu thay vì nộp thêm job:

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
GEO_JOB_ID=$(cat logs/fusion35_job_id.txt)
squeue -j "$GEO_JOB_ID" -o '%.12i %.12P %.12T %.12M %R'
```

Sau đó dùng lại lệnh `tail` hoặc `sacct` ở trên.

## 7. Dừng hoặc resume khi cần

Để chủ động dừng đúng job vừa nộp:

```bash
scancel "$GEO_JOB_ID"
```

Khi job cũ đã kết thúc và bạn muốn tiếp tục một lần chạy bị ngắt, nộp lại **cùng
script 35 GB ở mục 2**. Pipeline dùng checkpoint YOLO/SQLite/fusion để khôi phục
từng giai đoạn; epoch fusion bị ngắt sẽ chạy lại từ checkpoint epoch hoàn tất
gần nhất. Giữ nguyên source, split, cache và config cho resume. Một lỗi cấu hình
hoặc lỗi dữ liệu cần được xử lý theo log trước khi nộp lại.

Nguồn CLI: [sbatch](https://slurm.schedmd.com/sbatch.html),
[squeue](https://slurm.schedmd.com/squeue.html),
[sacct](https://slurm.schedmd.com/sacct.html).
