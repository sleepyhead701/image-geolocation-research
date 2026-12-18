# Gated Fusion v2 - Job 10429

Code snapshot: `/datastore/binhvp/phucdt/projects/geoguessr_gated_v2_20261105_221210`
Baseline: `/datastore/binhvp/phucdt/models/baseline_627_d4bcb202/best.pt`
Kết quả: `/datastore/binhvp/phucdt/runs/gated_v2_20261105_221210`

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
squeue -j 10429 -o '%.12i %.16j %.12T %.12M %R'
tail -n 80 -F /datastore/binhvp/phucdt/logs/gated_v2_10429.out
cat /datastore/binhvp/phucdt/runs/gated_v2_20261105_221210/status.json
```

Log và status.json được tạo khi scheduler bắt đầu job. `tail -F` sẽ đợi nếu file log chưa xuất hiện.
Thoát `tail` bằng Ctrl+C chỉ dừng theo dõi, không dừng job Slurm.

Kiểm tra hoàn tất:

```bash
sacct -j 10429 --format=JobID,State,ExitCode,Elapsed
cat /datastore/binhvp/phucdt/runs/gated_v2_20261105_221210/complete.json
cat /datastore/binhvp/phucdt/runs/gated_v2_20261105_221210/test_mean_std.csv
```

Resume sau khi job trước đã dừng (không chạy đồng thời):

```bash
sbatch --qos=mig2-35 --export='ALL,GEO_CODE_DIR=/datastore/binhvp/phucdt/projects/geoguessr_gated_v2_20261105_221210,GEO_SUITE_DIR=/datastore/binhvp/phucdt/runs/gated_v2_20261105_221210,GEO_BASELINE=/datastore/binhvp/phucdt/models/baseline_627_d4bcb202/best.pt' /datastore/binhvp/phucdt/projects/geoguessr_gated_v2_20261105_221210/hpc/train_gated_35gb.sbatch
```

Suite tự phục hồi cache/run từ checkpoint, không thay đổi `fusion_v1`.
Số liệu chính: `baseline_reference/test/metrics.json`, `validation_summary.csv`,
`test_summary.csv`, `test_mean_std.csv`. Chọn checkpoint đầy đủ qua
`selected_full_fusion_by_validation.json`. Mỗi cấu hình 3 seed; mean/std được
ghi sau khi toàn bộ train và các test cố định hoàn tất.
