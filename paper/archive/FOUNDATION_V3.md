# SigLIP 2 / StreetCLIP / DINOv2 — 124 quốc gia

Đây là thí nghiệm **frozen encoder + classifier**, chưa fine-tune encoder và
chưa thêm prototype/XAI. Mục đích là đo chất lượng representation và loss cho
dữ liệu lệch lớp trước khi tăng độ phức tạp. Không hứa trước mức tăng accuracy.

## Dữ liệu và đối chứng

- Giữ nguyên manifest đã sử dụng cho EfficientNet-B0: train 34.997, val 7.497,
  test 7.502; tổng 49.996 ảnh sau loại một ảnh trùng byte.
- Đầu ra luôn 124 nhãn. Val có ground truth của 106 nhãn, test có 111 nhãn;
  Macro-F1 tính trên các nhãn có ground truth, các dự đoán vẫn cạnh tranh trên
  toàn bộ 124 nhãn. Nhãn không có ảnh test có F1 `null`, không báo như đã đo.
- Class prior và trọng số loss chỉ dùng số lượng ảnh **train**. Các cohort trong
  báo cáo dùng số ảnh duy nhất toàn dataset để giữ định nghĩa của baseline.
- Chia tập hiện tại loại trùng byte; chưa bảo đảm độc lập theo tọa độ/cảnh.
- Cùng UI mask như baseline, không horizontal flip, không cắt mất mép ảnh.
  SigLIP 2 NaFlex dùng tối đa 512 patch và giữ tỉ lệ ảnh. StreetCLIP và DINOv2
  letterbox 336×336, padding theo mean của processor, tắt center crop. Đây là
  so sánh pipeline với tiền xử lý phù hợp encoder, không phải cùng input tensor.

Encoder pin đúng commit trong `geofusion/foundation_backbones.py`:

| Tên | Model | Feature |
|---|---|---|
| SigLIP 2-B/16 | google/siglip2-base-patch16-naflex | vision pooler, L2 |
| StreetCLIP | geolocal/StreetCLIP (ViT-L/14) | projected image embedding, L2 |
| DINOv2-B/14 | facebook/dinov2-base | CLS token, L2 |

Không đồng nhất kích thước mô hình: StreetCLIP lớn hơn hai encoder B/16.
Pretraining khác nhau, chưa kiểm chứng trùng lặp dữ liệu pretraining.

## Năm classifier cho mỗi encoder

1. `linear_ce`: linear có bias + cross-entropy, làm đối chứng thông thường.
2. `cosine_ce`: cosine classifier, scale 25 + cross-entropy.
3. `cosine_weighted`: cosine + sqrt-inverse weighting, giới hạn tỉ lệ 10,
   chuẩn hóa trọng số có kỳ vọng 1 trên phân phối train; không oversampling.
4. `cosine_la_tau05`: cosine + logit-adjusted CE, tau = 0,5.
5. `cosine_la_tau1`: cosine + logit-adjusted CE, tau = 1.

Logit adjustment **khi train**: `CE(logits + tau * log(train_prior), y)`.
Khi val/test/inference dùng **raw logits**, không trừ prior lần nữa và không
chồng thêm class weight. Cosine CE tách tác động classifier khỏi tác động loss.

Mỗi cấu hình seed 406/407/408: tối đa 100 epoch, early stopping 10 theo
validation Macro-F1, AdamW + cosine LR. Batch ảnh 16, AMP FP16 cho encoder;
batch head 512, FP32. Đặc trưng frozen cache một lần cho mỗi encoder; thống kê
ảnh val/test không dùng để fit chuẩn hóa hay tối ưu classifier. Cache bao gồm
test chỉ để tiết kiệm forward, label test không tham gia training/selection.

Kế hoạch hiện tại: **3 encoder × 5 head × 3 seed = 45 runs**. Theo yêu cầu
người dùng, dùng DINOv2-B/14 công khai trong lúc chờ DINOv3 được cấp quyền.
Không ghi kết quả DINOv2 thành DINOv3. Cả ba model hiện tại tải không cần token.
Nếu cấu hình một model gated chưa được cấp quyền, suite đánh dấu
`partial_complete.json`, `pending_models.json`, không giả lập kết quả model đó.

Chọn cấu hình theo **mean Macro-F1 validation qua ba seed**, tie-break Top-1;
sau đó chọn deployment seed theo validation. Test tất cả cấu hình định trước
sau khi train các model truy cập được. `test_mean_std.csv` ghi mean và sample
standard deviation; không dùng test để chọn model. Muốn bổ sung DINOv3 sau
này phải dùng config/output mới, không đổi danh sách encoder của run hiện tại.

## Chạy và resume trên HPC

Tất cả môi trường, cache, model, code, log và output ở `/datastore/binhvp/phucdt`.
`envs/foundation_v3` chứa dependencies HF riêng và tham chiếu thư viện torch của
`envs/fusion` theo cơ chế chỉ đọc. Không nâng cấp/cài đè môi trường Fusion cũ.
`requirements-foundation.txt` pin dependencies; `hpc/bootstrap_foundation.sh`
tái tạo overlay khi cần. Không xóa/thay đổi môi trường Fusion được tham chiếu.

```powershell
# Trên máy Windows, triển khai snapshot mới rồi nộp job MIG 35GB.
python hpc/deploy_foundation_v3.py --submit
```

Script ghi `artifacts/foundation_v3_deployment.json` và hướng dẫn đúng job,
đường dẫn, lệnh resume vào `output/foundation_v3_run.md`. Slurm chạy độc lập
kết nối SSH; tắt máy cá nhân hoặc đóng VS Code không dừng job.

Feature cache ghi progress sau mỗi batch, verify ảnh với SHA manifest và
verify pretrained files. Head lưu nguyên tử `best.pt`, `last.pt`, optimizer,
scheduler, history và provenance. Resume cùng snapshot/config tự bỏ qua phần
đã hoàn tất, chạy tiếp batch/epoch dang dở; đổi config/source phải dùng run mới.
`flock` ngăn hai job cùng ghi một suite. Không chạy resume khi job cũ còn chạy.
Walltime mỗi allocation là 12 giờ để dễ được scheduler xếp backfill; nếu hết
walltime thì nộp lại cùng lệnh resume. Không thay giới hạn epoch hay dừng sớm
theo thời gian trong code; checkpoint/cache vẫn giữ phần đã hoàn tất.

Mỗi snapshot có `snapshot_sha256.json`. Slurm dùng source snapshot, không dùng
thư mục code cũ đang chỉnh sửa. Mỗi suite có output riêng; không ghi vào
`runs/fusion_v1` hay `runs/gated_v2_*`.

## DINOv3 yêu cầu quyền truy cập

Tài khoản Hugging Face `dtphuc701` hiện chưa được Meta cấp quyền. Đăng nhập và
xin quyền tại [model chính thức](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m).
Sau khi được duyệt, dùng `hpc/prefetch_dinov3.py` trên máy Windows để tải đúng
revision vào HPC. Token chỉ truyền qua stdin SSH mã hóa và giữ trong memory,
không ghi vào repo, server, argv, hay log. Sau đó triển khai thí nghiệm DINOv3
với config/output mới. Run hiện tại vẫn được ghi tên DINOv2 đúng model.

## Kết quả và sử dụng model

- `experiment_plan.json`, `environment.json`, `environment-freeze.txt`:
  nguồn code, manifest, model revisions, config và môi trường.
- `encoder_preflight.json`: mỗi model phải load đủ trọng số và forward một
  ảnh thành feature hữu hạn trước khi xử lý toàn bộ dataset.
- `<encoder>/features/`: feature cache, row mapping, checksum/progress.
- `<encoder>/<head>/seed_<seed>/`: `best.pt`, `last.pt`, history, báo cáo val/test.
- Báo cáo mỗi split: metrics, per-class, confusion matrix, confused pairs và
  predictions CSV. Giữ nhãn không có test là null.
- `validation_summary.csv`, `selected_by_validation.json`, `test_summary.csv`,
  `test_mean_std.csv`, `complete.json` hoặc `partial_complete.json`.

Checkpoint head không chứa trọng số encoder hàng GB. Khi triển khai phải giữ
cả `best.pt` và thư mục model pretrained đúng revision/checksum.

```bash
python -m geofusion.foundation_predict --image /path/to/image.jpg \
  --checkpoint /path/to/run/best.pt \
  --models-root /datastore/binhvp/phucdt/models/foundation_v3 \
  --output /datastore/binhvp/phucdt/runs/my_prediction --device cuda:0
```

Chỉ dùng GPU trong allocation Slurm. Softmax score chưa được calibration.

## Nguồn

- [SigLIP 2, model card](https://huggingface.co/google/siglip2-base-patch16-naflex).
- [StreetCLIP, model card](https://huggingface.co/geolocal/StreetCLIP).
- [DINOv3, model card](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m).
- [DINOv2, model card](https://huggingface.co/facebook/dinov2-base).
- [Long-tail learning via logit adjustment, ICLR 2021](https://arxiv.org/abs/2007.07314).
