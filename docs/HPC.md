# StreetCLIP Top-10 trên Slurm MIG 35GB

Chạy các lệnh trong Bash sau khi đã đăng nhập HPC.
Đặt tất cả đường dẫn ghi vào thư mục được cấp cho bạn.
Code không chứa thông tin đăng nhập server.

```bash
export GEO_ROOT=/path/to/your/authorized-directory
export GEO_CODE_DIR="$GEO_ROOT/projects/image-geolocation-research"
export GEO_PYTHON="$GEO_CODE_DIR/.venv/bin/python"
export GEO_SEED=406
mkdir -p "$GEO_ROOT/logs" "$GEO_ROOT/data"
cd "$GEO_CODE_DIR"

sbatch --export=ALL \
  --output="$GEO_ROOT/logs/streetclip_%j.out" \
  --error="$GEO_ROOT/logs/streetclip_%j.err" \
  hpc/full_train_mig35.sbatch
```

Script yêu cầu account `uit`, partition `normal`, QoS `mig2-35`,
`gpu:2g.35gb:1`, 4 CPU, RAM 48GB, giới hạn 3 ngày.
Đổi các trường SBATCH nếu cluster của bạn có cấu hình khác.
Dataset nằm tại `$GEO_ROOT/data/compressed_dataset`.
Script tạo/reuse cache global rồi chạy toàn bộ pipeline cho **một seed**.
Nộp seed 407 và 408 sau khi job trước đã xong bằng cách đổi `GEO_SEED`.

Kiểm tra và xem log (thay JOB_ID bằng ID Slurm trả về):

```bash
squeue -j JOB_ID -o "%.18i %.12T %.12M %R"
tail -F "$GEO_ROOT/logs/streetclip_JOB_ID.out"
sacct -j JOB_ID --format=JobID,State,Elapsed,ExitCode
```

## Chạy tiếp và kiểm tra đầu ra

Nếu job bị ngắt trong lúc trích đặc trưng hoặc huấn luyện, nộp lại cùng seed, cấu hình và thư mục để tiếp tục. Giữ mã nguồn và metadata cố định trong suốt lần chạy. Chạy các seed lần lượt để tránh tranh chấp khóa cache. Đặt bản clone bên trong `GEO_ROOT` để bước chuẩn bị chấp nhận đường dẫn tới split.

Mỗi seed lưu vào `$GEO_ROOT/runs/full_train/seed_SEED/`. Cặp `base.pt` và `uniform.pt` đi cùng `validation.json` và `training_complete.json`. Bước đánh giá ghi `test/metrics.json`, `test/per_class.csv` và `test/predictions.csv`.

Nếu thư mục `test/` đã có dữ liệu, lệnh đánh giá dừng để bảo vệ kết quả cũ. Có thể chạy lại riêng bước đánh giá trong phiên GPU với một thư mục đầu ra mới, chẳng hạn khi bước ghi báo cáo bị ngắt.

```bash
"$GEO_PYTHON" -m geofusion.full_eval evaluate --root "$GEO_ROOT" --seed "$GEO_SEED" \
  --output "$GEO_ROOT/runs/full_train/seed_$GEO_SEED/replay"
```

Lệnh tổng hợp trong [README](../README.md) đọc thư mục `test/` của từng seed. Script [train_mig35.sbatch](../hpc/train_mig35.sbatch) vẫn dành cho phiên bản v1.
