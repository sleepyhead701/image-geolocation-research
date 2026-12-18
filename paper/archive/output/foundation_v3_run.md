# Foundation v3 — job 10680

Code: `/datastore/binhvp/phucdt/projects/geoguessr_foundation_v3_20261106_112149`
Kết quả: `/datastore/binhvp/phucdt/runs/foundation_v3_20261106_112149`
GPU: MIG 2g.35gb, QoS mig2-35. Slurm tự chạy khi đóng SSH/tắt máy.
Kế hoạch 45 runs (SigLIP 2 + StreetCLIP + DINOv2 × 5 classifier × 3 seed), đủ 124 output labels.
Encoder frozen; chỉ train classifier. Không bật prototype/XAI ở lượt này.
DINOv2-B/14 công khai được dùng theo yêu cầu người dùng trong lúc đợi quyền
DINOv3. Không báo kết quả DINOv2 thành DINOv3. Cả ba model hiện tại không cần token.
Walltime 12 giờ mỗi allocation; nếu hết thời gian thì resume cùng lệnh dưới.

## Xem khi bạn cần

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
squeue -j 10680 -o '%.12i %.12T %.12M %R'
tail -n 40 /datastore/binhvp/phucdt/logs/foundation_v3_10680.out
cat /datastore/binhvp/phucdt/runs/foundation_v3_20261106_112149/status.json
sacct -j 10680 --format=JobID,State,ExitCode,Elapsed
```

## Resume (chỉ sau khi job cũ đã dừng)

```bash
sbatch --qos=mig2-35 --export='ALL,GEO_CODE_DIR=/datastore/binhvp/phucdt/projects/geoguessr_foundation_v3_20261106_112149,GEO_SUITE_DIR=/datastore/binhvp/phucdt/runs/foundation_v3_20261106_112149' /datastore/binhvp/phucdt/projects/geoguessr_foundation_v3_20261106_112149/hpc/train_foundation_35gb.sbatch
```

Tự resume feature batch và classifier epoch. Không đổi snapshot/config.
Để thêm DINOv3 sau khi được duyệt: tải bằng `python hpc/prefetch_dinov3.py`
trên Windows, rồi dùng config/output mới. Không đổi plan của run DINOv2 này.

## Sau khi hoàn tất

Trong thư mục kết quả: `test_mean_std.csv`, `test_summary.csv`,
`validation_summary.csv`, `selected_by_validation.json`, và `complete.json`
hoặc `partial_complete.json`. Mỗi encoder/head/seed giữ best.pt, last.pt và
báo cáo riêng. Nhãn không có ground truth test được ghi null.
Giữ pretrained assets ở `/datastore/binhvp/phucdt/models/foundation_v3` khi dùng head.
Kết quả Fusion cũ được giữ nguyên. Không có monitor tự động.
