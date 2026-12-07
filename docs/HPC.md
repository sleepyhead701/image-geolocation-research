# Nộp job trên Slurm MIG 35GB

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
  hpc/train_mig35.sbatch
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

Nếu job bị hết walltime/ngắt ngoài ý muốn, nộp lại cùng seed và cùng đường dẫn
để tiếp tục. Source/config thay đổi thì dùng thư mục run/cache mới.
Job hoàn thành xuất `$GEO_ROOT/runs/streetclip672/seed_SEED/inference.pt`,
`test/metrics.json`, `test/per_class.csv` và `test/predictions.csv`.
Đóng terminal sau khi sbatch đã trả Job ID không làm dừng job.
