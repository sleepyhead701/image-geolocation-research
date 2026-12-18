# Fusion v2: baseline quốc gia cố định + residual có gate

Baseline là checkpoint epoch 14 từ `C:/Users/RESEARCHER/Downloads/bestpt.zip`,
SHA-256 `d4bcb2020b2afb8f5da9e3470fb1a1c811ac2a6eef63fc9be89f780fc40b8f60`.
Nó có 124 nhãn, validation Macro-F1 0,3616857510; test gốc Top-1 62,703279%.

## Kiến trúc và các bất biến

Giữ nguyên **cả EfficientNet-B0 và classifier quốc gia**, đóng băng parameters,
BatchNorm và Dropout ở eval. Optimizer chỉ nhận tham số nhánh phụ.

```
logits = logits_baseline
       + sign_present * sign_gate * sign_delta
       + road_present * road_gate * road_delta
```

Lớp chiếu cuối mỗi `delta` được khởi tạo zero, gate ban đầu sigmoid(-1,5),
không zero gate. Đầu ra trước train bằng logits baseline. Khi không có cue,
phần điều chỉnh tương ứng bằng zero. Mỗi lần lưu checkpoint đều kiểm tra hash
tensor baseline, gồm cả buffers, để phát hiện thay đổi ngoài ý muốn.

Nhánh biển dùng YOLO11n đã train, crop encoder MobileNetV3-small, attention có
mask và prior confidence/kích thước. Gate nhận ngữ cảnh baseline, độ bất định,
confidence, kích thước và độ nét crop. Nhánh road dùng cache OpenCV 29 chiều,
chuẩn hóa chỉ bằng train, gate nhận ngữ cảnh và mức hỗ trợ màu/đường thẳng/ROI.
Đây vẫn là heuristic vạch đường, chưa phải phân đoạn có giám sát.

Baseline được cache đặc trưng và logits **không augmentation** một lần.
Crop train có brightness/contrast jitter 0,1. Cách xử lý này giống nhau giữa
các đối chứng; không tuyên bố tương đương việc train lại baseline từ ImageNet.

## Suite được chốt trước

| Tên | Thành phần bổ sung | Gate |
|---|---|---|
| `baseline_reference` | Không | Không train; đánh giá checkpoint gốc |
| `sign_gate` | Biển | Học theo ảnh |
| `road_gate` | Road | Học theo ảnh |
| `both_fixed` | Biển + road | Hệ số cố định sigmoid(-1,5) |
| `both_gate` | Biển + road | Học theo ảnh |

Bốn cấu hình train chạy seed **406, 407, 408**, tổng cộng **12 run**, tuần tự
trên một MIG 2g.35gb. `both_fixed` giữ cùng attention/head và cùng biên độ gate
ban đầu với `both_gate`, nhằm tách tác dụng học gate khỏi thay đổi hệ số ban đầu.

Chung: batch 64; tối đa 30 epoch; warm-up crop encoder 2 epoch; patience 5 theo
validation Macro-F1; LR head 5e-4, crop 1e-5; AdamW; cosine; AMP; gradient clip 1;
weighted CE như baseline; L2 correction 0,001; branch dropout 0,1.
Không có LR cho EfficientNet vì nó luôn đóng băng.

Baseline ở epoch 0 là ứng viên chọn best. Nếu không vượt validation baseline,
run có thể chọn lại epoch 0; phải báo rõ `baseline_candidate_selected=true`,
không tuyên bố nhánh phụ đã cải thiện khi chỉ chọn lại baseline.

## Quy trình và kết quả

1. Xác thực baseline, labels, manifest và code/cache fingerprint.
2. Tính cache frozen baseline, xác thực SHA-256 từng ảnh; có resume theo prefix.
3. Đánh giá lại baseline. Nếu lệch Top-1 test gốc quá 0,1 điểm phần trăm hoặc
   Macro-F1 quá 0,002 thì dừng trước train để tránh dùng nhầm checkpoint.
4. Train đủ 12 run, chỉ chọn checkpoint/seed theo validation.
5. Đánh giá test các cấu hình đã chốt, xuất từng seed và mean/std; không chọn
   cấu hình bằng test. Chạy demo đầy đủ từ ảnh thô với seed `both_gate` chọn bằng validation.

Mỗi suite nằm trong thư mục mới `/datastore/binhvp/phucdt/runs/gated_v2_<timestamp>`;
code snapshot riêng `/datastore/binhvp/phucdt/projects/geoguessr_gated_v2_<timestamp>`.
`fusion_v1` và code cũ không được ghi đè.

File trong suite:

- `experiment_plan.json`, `environment.json`, `baseline_reproduction.json`.
- `status.json`: stage/variant/seed đang chạy.
- `baseline_reference/val`, `baseline_reference/test`: số liệu checkpoint gốc.
- `<variant>/seed_<seed>/best.pt`, `last.pt`, `history.csv`, `history.json`.
- `<variant>/seed_<seed>/features_provenance.json`: detector/cache cần khi suy luận.
- `<variant>/seed_<seed>/validation/`, `test/`: metrics, dự đoán, bảng lớp, confusion matrix.
- `validation_summary.csv`, `test_summary.csv`, `test_mean_std.csv`.
- `selected_by_validation.json`: phương án tốt nhất tổng thể theo validation.
- `selected_full_fusion_by_validation.json`: seed tốt nhất của **both_gate**.
- `demo/`: suy luận từ ảnh thô bằng YOLO + EfficientNet + road + gated residual.
- `complete.json`: chỉ xuất khi cả suite hoàn tất. Job kết thúc và trả GPU.

## Theo dõi và resume

Đường dẫn chính xác, job ID và lệnh theo dõi của lần triển khai hiện tại được
ghi vào `artifacts/gated_v2_deployment.json` và hướng dẫn `output/gated_v2_run.md`.
Trong terminal HPC, source environment trước khi gọi Slurm:

```bash
cd /datastore/binhvp/phucdt
source projects/geoguessr/hpc/environment.sh
cat logs/gated_v2_latest.json
```

Chỉ nộp lại **cùng snapshot, suite và config** khi job trước đã kết thúc hoặc lỗi.
Suite có lock chống hai job ghi cùng output. Nó tái dùng cache đã kiểm chứng,
bỏ qua run đã hoàn tất và khôi phục optimizer/scheduler/scaler từ checkpoint
nguyên vẹn mới nhất. Không nộp lại trong khi job cũ vẫn chạy.

Suy luận ảnh mới (bên trong một GPU allocation, hoặc thêm `--device cpu`):

```bash
python -m geofusion.residual_predict \
  --image /duong/dan/anh.jpg \
  --checkpoint /duong/dan/both_gate/seed_406/best.pt \
  --detector /datastore/binhvp/phucdt/runs/sign_detector/weights/best.pt \
  --output /datastore/binhvp/phucdt/runs/du_doan_moi
```

Chọn checkpoint theo `selected_full_fusion_by_validation.json`, không mặc định
seed 406 sẽ tốt nhất. Copy kèm `features_provenance.json` khi mang checkpoint đi.
