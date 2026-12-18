# CS406 — GeoGuessr, phân loại 124 nhãn

Repository gồm pipeline EfficientNet-B0, các notebook Kaggle huấn luyện/resume, code đánh giá Qwen riêng, tài liệu khảo sát và báo cáo PDF trong `output/pdf/`. Ảnh gốc và trọng số không nằm trong Git; metadata chia tập được giữ tại `artifacts/baseline124/`. Xem [quy ước lưu dữ liệu và checkpoint](DATASET.md).

Hệ thống kết hợp mới nằm trong `geofusion/`: **EfficientNet-B0 toàn cảnh + YOLO11n/encoder crop biển báo + đặc trưng vạch đường OpenCV + fusion MLP**. Script triển khai HPC, cài đặt, Slurm, checkpoint/resume và hướng dẫn SSH nằm trong [HUONG_DAN_HPC.md](HUONG_DAN_HPC.md). Kết quả baseline cũ không phải kết quả hệ thống kết hợp; chỉ báo cáo kết quả fusion sau khi job thực nghiệm hoàn tất.

Để mở thư mục riêng trên HPC bằng PowerShell, WSL/Ubuntu hoặc GUI (WinSCP/VS Code), xem [TRUY_CAP_HPC.md](TRUY_CAP_HPC.md). Code và môi trường đã có sẵn; job 10009 đã hủy để bạn chủ động chạy huấn luyện sau.

Phần hướng dẫn baseline dưới đây vẫn dùng **phân loại toàn cảnh EfficientNet-B0 pretrained ImageNet**, tất cả 124 nhãn quốc gia/vùng lãnh thổ. Baseline chạy được một GPU hoặc **DDP trên T4 × 2**; mã và notebook baseline này được giữ nguyên, tách khỏi hệ thống kết hợp.

## 1. Cài đặt

Python 3.10 trở lên. Trên Kaggle chọn **GPU T4 × 2** và bật Internet lần đầu để tải trọng số ImageNet khoảng 20 MB. Giữ cặp torch/torchvision CUDA tương thích đã có trong môi trường.

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -c "import torch; print(torch.__version__); print(torch.cuda.device_count())"
```

Máy khác cần cài bản PyTorch CUDA thích hợp theo [hướng dẫn chính thức](https://pytorch.org/get-started/locally/). Không cài bản CPU rồi kỳ vọng torchrun sử dụng T4. Huấn luyện nhiều GPU dùng Linux/NCCL; Windows có thể chạy một GPU.

Đã tạo môi trường kiểm tra riêng `.venv` trên máy hiện tại, tái sử dụng torch CUDA đang có và cài Pillow mới bên trong venv; không thay Pillow của Python toàn hệ thống.

## 2. Cấu trúc dữ liệu

```text
compressed_dataset/
  Japan/*.jpg
  Thailand/*.jpg
  ... đủ 124 thư mục nhãn
configs/t4x2.json
geobaseline/
scripts/run_t4x2.sh
notebooks/kaggle_t4x2.ipynb
```

`--data-root` phải trỏ thẳng vào thư mục chứa 124 thư mục nhãn. Đường dẫn trong manifest là tương đối nên có thể chuyển dataset và manifest sang Kaggle mà không phải đổi tên ảnh.

## 3. Chuẩn bị dữ liệu: chạy một lần rồi cố định split

```bash
python -u -m geobaseline.prepare \
  --data-root /path/to/compressed_dataset \
  --output artifacts/baseline124 \
  --workers 4
```

Chương trình đọc, **giải mã đầy đủ và SHA-256 tất cả ảnh**; ghi riêng ảnh lỗi, bỏ bản sao trùng byte, tạo ánh xạ nhãn theo thứ tự alphabet. Không sửa ảnh gốc. Không đọc lại hash cache cũ để tránh dùng nhầm ảnh đã thay đổi.

Quy tắc theo **số nhóm ảnh độc lập sau gom nhóm**, cho từng nhãn:

| Số nhóm | Quy tắc |
|---|---|
| 1 | Chỉ train; không có val/test độc lập |
| 2 | Một nhóm train, một nhóm test; không có val |
| Từ 3 | Gần 70/15/15 theo số nhóm; ít nhất một nhóm cho mỗi tập |

Với lớp 3–ít ảnh, tỷ lệ sẽ khác 70/15/15 để giữ dữ liệu độc lập cho mỗi tập. Nhóm lớn có thể làm tỷ lệ theo số ảnh lệch thêm. Mô hình vẫn có 124 đầu ra; **không tự bỏ lớp hiếm** và không nhân bản ảnh qua các tập.

Kết quả đã chạy trên dataset ở workspace:

| | Train | Val | Test |
|---|---:|---:|---:|
| Ảnh | 34.997 | 7.497 | 7.502 |
| Nhãn có ảnh | 124 | 106 | 111 |

49.997 ảnh gốc → 49.996 ảnh duy nhất, không thấy ảnh lỗi, bỏ một bản sao trong Ghana. Seed = 406. Các số có thể đổi nếu bổ sung nhóm địa điểm, thay dữ liệu hoặc đổi seed.

Tệp sinh ra:

- `manifest.csv`: ảnh, nhãn/id, split, SHA-256, group ID, kích thước.
- `labels.json`: ánh xạ đầy đủ 124 đầu ra.
- `class_support.csv`: số ảnh và nhóm mỗi lớp; train/val/test và chính sách lớp hiếm.
- `duplicates.csv`, `image_errors.csv`: các tệp bị loại khỏi manifest.
- `summary.json`: thống kê, seed, fingerprint của manifest/nhãn/support.

Không ghi đè thư mục prepared đang có; chọn thư mục mới khi đổi quy trình. Train/evaluate kiểm tra fingerprint để ngăn dùng nhầm split hoặc label mapping.

**Giới hạn quan trọng:** mặc định mới gom ảnh trùng byte, chưa chứng minh độc lập địa lý. Muốn gom ảnh gần trùng/cùng panorama/địa điểm đã kiểm tra, cung cấp CSV:

```csv
relative_path,group_id
Japan/image_a.jpg,pano_001
Japan/image_b.jpg,pano_001
```

```bash
python -m geobaseline.prepare --data-root /path/to/data \
  --output artifacts/grouped124 --groups-csv reviewed_groups.csv
```

Ảnh không được liệt kê có nhóm riêng theo hash. Các liên kết qua ảnh trùng được hợp nhất trước khi bỏ bản sao, tránh mất liên kết nhóm. Ảnh trùng byte khác nhãn hoặc một nhóm được gán các nhãn mâu thuẫn sẽ báo lỗi để người dùng sửa, không âm thầm đổi nhãn.

## 4. Tiền xử lý và xem ảnh mẫu

```bash
python -m geobaseline.preview --data-root /path/to/data \
  --prepared artifacts/baseline124 --config configs/t4x2.json \
  --output artifacts/preprocessing_preview.jpg --limit 12
```

- Che bảng điểm, minimap, điều khiển trái, footer và vùng mũi tên điều hướng.
- Hai bộ mask theo tỷ lệ viewport, dựa trên ảnh thực tế 1536×662 và 1030×703.
- Resize giữ tỷ lệ và padding đến **512×256**, không center crop mất hai mép ảnh.
- Chuẩn hóa mean/std ImageNet. Train thêm brightness/contrast nhẹ; val/test không augmentation.
- Không lật ngang/dọc, không đổi màu mạnh.

Các mask là hình chữ nhật **xấp xỉ và khá bảo thủ**, nhất là vùng mũi tên: có thể che một phần mặt đường và chưa bắt mọi overlay di động. Cần xem preview trước một thí nghiệm dài. Cấu hình `mask_ui=false` phục vụ thí nghiệm đối chứng, không được trộn preprocessing khác nhau giữa train và test. Khi sửa tọa độ mask, tăng `PREPROCESSING_VERSION` và dùng run mới; checkpoint lưu cấu hình preprocessing.

Preview chỉ chọn ảnh thuộc train, ưu tiên kèm một ảnh có tỷ lệ viewport hẹp nếu có.

## 5. Huấn luyện hai T4

Từ thư mục gốc mã nguồn:

```bash
python -u -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m geobaseline.train \
  --data-root /path/to/data \
  --prepared artifacts/baseline124 \
  --config configs/t4x2.json \
  --output runs/baseline124
```

Cấu hình mặc định:

| Tham số | Giá trị |
|---|---|
| Backbone | EfficientNet-B0 pretrained ImageNet |
| Đầu ra | 124, lấy đúng `labels.json` |
| Đầu vào | 512×256 |
| Batch mỗi GPU | 32 |
| Effective batch T4×2 | 64 với accumulation=1 |
| Epoch tối đa | 20; 2 epoch đầu chỉ train classifier |
| Optimizer | AdamW, LR head 1e-3 / backbone 1e-4 |
| Scheduler | Cosine |
| Lệch lớp | Trọng số căn bậc hai nghịch tần suất train, chặn tỷ lệ rare/common ở 10 |
| Precision | CUDA FP16 AMP + GradScaler, initial scale 1024 |
| BatchNorm | Giữ running statistics khi fine-tune |
| Chọn checkpoint | Validation Macro-F1 trên nhãn có mẫu val |
| Early stopping | 5 epoch không cải thiện |

Trọng số chỉ tính từ train, chuẩn hóa để trọng số kỳ vọng mỗi mẫu bằng 1. Không oversample ảnh singleton lặp hàng nghìn lần. Cách này giảm lệch lớp nhưng không tạo thêm địa điểm cho lớp hiếm. Loss train là mean của CE từng mẫu nhân trọng số; validation NLL không dùng trọng số lớp.

Mỗi GPU có một tiến trình. DDP được dựng lại khi mở backbone để các tham số vừa unfreeze được đồng bộ gradient. Train sampler có thể đệm tối đa world_size−1 mẫu để hai rank có cùng số bước; **val/test không đệm hoặc lặp mẫu**. Validation dùng model chưa bọc DDP sau đồng bộ buffers để tránh deadlock khi shard có số batch khác nhau.

Nếu hết VRAM: đổi `batch_size` từ 32 xuống 16 và `accumulation_steps` từ 1 lên 2 trong một config mới. Effective batch vẫn 64 trên hai GPU. Đây là cấu hình khởi đầu, không phải kết quả đo VRAM trên T4. Hai GPU không tự cộng VRAM thành một không gian 32 GB.

Tệp trong run: `best.pt`, `last.pt`, `config.json`, `labels.json`, `class_weights.csv`, `history.csv/json`, `last_validation.json`, `environment.json`. History ghi số optimizer step thực sự cập nhật và số step AMP phải bỏ qua khi overflow. Checkpoint gồm optimizer/scheduler/scaler, epoch, cấu hình và fingerprint split. Test không được đọc trong lúc train.

Tiếp tục một run bị ngắt, với **cùng config, world size và thư mục run**:

```bash
python -u -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m geobaseline.train --data-root /path/to/data \
  --prepared artifacts/baseline124 --config configs/t4x2.json \
  --output runs/baseline124 --resume runs/baseline124/last.pt
```

Resume ở ranh giới epoch; cấp seed lại theo epoch/rank. Với `deterministic=false`, không cam kết bitwise giống nhau giữa các GPU/môi trường. Không sửa thủ công tổng số epoch trong config checkpoint.

Để chủ động kéo dài từ checkpoint 20 lên tối đa 30 epoch, thêm `--extend-epochs 30 --resume-patience 5` vào lệnh resume với config gốc. Trainer giữ AdamW/AMP/lịch sử/bộ đếm dừng sớm, nối một lịch cosine từ LR hiện tại đến giới hạn mới; lần resume sau giữ nguyên lịch đã nối. Chỉ khi LR checkpoint bằng 0 mới dùng 1% LR gốc. Notebook `notebooks/kaggle_t4x2_resume.ipynb` đã nhúng cập nhật trainer nên dùng được với code ZIP cũ. Xem [hướng dẫn resume 30 epoch](HUONG_DAN_RESUME_30_EPOCH.md).

## 6. Đánh giá checkpoint đã chọn

```bash
python -u -m torch.distributed.run --standalone --nproc_per_node=2 \
  -m geobaseline.evaluation \
  --data-root /path/to/data --prepared artifacts/baseline124 \
  --checkpoint runs/baseline124/best.pt \
  --split test --output runs/baseline124/test
```

Cũng chạy được bằng `python -m geobaseline.evaluation ...` trên một GPU. **Một và hai GPU phải đánh giá đúng cùng tập ảnh**, không làm tròn số mẫu cho vừa số GPU.

Kết quả:

- `metrics.json`: Macro-F1 supported, weighted F1, top-1/3/5, NLL, độ phủ nhãn, danh sách lớp không có test, mốc luôn đoán lớp train nhiều nhất, throughput gồm đọc ảnh.
- `per_class.csv`: đủ 124 dòng; lớp không có test để trống F1/recall thay vì coi như đã được kiểm chứng.
- `confusion_matrix.csv/png`: đủ 124 hàng/cột, ảnh chuẩn hóa theo hàng. Hàng trống nghĩa là không có ground truth, không phải nhận sai 100%.
- `confused_pairs.csv`: các cặp nhầm thường gặp.
- `predictions.csv`: mỗi ảnh một dòng, nhãn thật, dự đoán và điểm top-5.
- Các nhóm 1–19, 20–99, 100–499, ≥500 ảnh: phân theo **số ảnh duy nhất sau làm sạch**, có metric và độ phủ riêng. F1 mỗi lớp vẫn tính từ toàn bộ confusion matrix, gồm false positive từ nhóm khác; không đổi danh sách ứng viên 124 nhãn khi xem nhóm con.

Chỉ số chọn model trên val có 106 nhãn; test có 111 nhãn. Luôn công bố khác biệt này và số mẫu, nhất là các lớp chỉ có 1–2 mẫu test. Không diễn giải Macro-F1 supported thành chất lượng được chứng minh của đủ 124 nhãn.

Tập dữ liệu không có GPS nên không tính sai số kilomet. Score softmax chưa hiệu chỉnh, không đảm bảo biết từ chối ảnh ngoài 124 nhãn. Pretraining có thể giao nhau với dữ liệu hiện tại và chưa được xác minh.

## 7. Chạy cả pipeline trên Kaggle

Notebook mẫu: `notebooks/kaggle_t4x2.ipynb`. Hướng dẫn từng bước: `HUONG_DAN_KAGGLE_T4X2.md`. Notebook nhận cả thư mục Kaggle đã giải nén và ZIP còn nguyên qua `CODE_SOURCE` / `PREPARED_SOURCE`; `DATA_ROOT` luôn trỏ vào thư mục ảnh đã giải nén, chứa trực tiếp 124 thư mục nhãn. Hoặc dùng script:

```bash
bash scripts/run_t4x2.sh /kaggle/input/YOUR_DATASET/compressed_dataset /kaggle/working/baseline124
```

Script chuẩn bị dữ liệu nếu chưa có, tạo preview, train 2 GPU và đánh giá test bằng `best.pt`. Để kiểm tra mask trước khi train, chạy riêng các lệnh ở mục 3–4. Kết quả nằm trên `/kaggle/working`; tải về hoặc lưu phiên bản notebook để giữ checkpoint khi session kết thúc.

Code ZIP `dist/geoguessr_baseline.zip` không chứa dataset hoặc checkpoint kiểm tra. Giải nén vào working directory rồi cài package. Notebook cho phép chọn đường dẫn dataset, code ZIP và đường dẫn manifest chuẩn bị sẵn. Muốn tái dùng đúng split ở máy này, tải thêm thư mục `artifacts/baseline124` hoặc ZIP split được cung cấp; không chạy prepare lại với seed/nhóm khác.

## 8. Chạy kiểm tra nhanh và dự đoán một ảnh

Smoke check (2 epoch, mỗi epoch 3 batch train và 2 batch val):

```bash
python -u -m geobaseline.train --data-root /path/to/data \
  --prepared artifacts/baseline124 --config configs/smoke.json \
  --output runs/smoke --max-train-batches 3 --max-val-batches 2
```

Smoke config dùng pretrained và input nhỏ hơn để kiểm tra luồng head → fine-tune, AMP, accumulation, save/load. Checkpoint được đánh dấu `smoke_run=true`; **không dùng điểm số smoke làm kết quả đồ án** và không resume smoke thành full run. Khi thêm `--max-batches` lúc evaluation, report cũng được đánh dấu partial.

```bash
python -m geobaseline.predict --checkpoint runs/baseline124/best.pt \
  --image /path/to/example.jpg --top-k 5
```

Chạy unit tests và probe DDP trên CPU:

```bash
python -m pip install -e ".[test]"
python -m pytest -q
python -m torch.distributed.run --standalone --nproc_per_node=2 \
  tests/ddp_probe.py --output artifacts/ddp_probe.json
```

Probe dùng 5 ảnh giả lập chia 3/2 giữa hai rank, tạo số batch không bằng nhau, kiểm tra không treo và mỗi ảnh có đúng một dự đoán. Có thêm `--spawn-file-store` để kiểm tra backend Gloo không qua torchrun/TCPStore khi môi trường hỗ trợ. Bản PyTorch Windows trên máy kiểm tra hiện không khởi tạo được TCPStore/Gloo; probe phân tán chưa chạy thành công tại đây. Đã kiểm tra logic shard bằng unit test và huấn luyện AMP trên một GPU. Các kiểm tra này không thay thế xác minh DDP/NCCL và hiệu năng trên hai T4; xem `artifacts/verification.json` cho các kiểm tra thực sự đã chạy.

## Tài liệu triển khai

- [Torchvision EfficientNet-B0](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.efficientnet_b0.html)
- [PyTorch torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)
- [DistributedDataParallel](https://docs.pytorch.org/docs/stable/generated/torch.nn.parallel.DistributedDataParallel.html)
- [Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/amp.html)
