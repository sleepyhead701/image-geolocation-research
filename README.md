# Image Geolocation Research

Nghiên cứu nhận diện quốc gia và vùng lãnh thổ từ ảnh đường phố, sử dụng biểu diễn pretrained, xử lý dữ liệu lệch lớp và kết hợp thông tin toàn cảnh–cục bộ.

Mã nguồn của cấu hình **StreetCLIP + LoRA 672 × 294 + cosine classifier + logit adjustment τ = 0,5 + rerank Top‑5 theo ứng viên**.
Đầu vào là ảnh đường phố; đầu ra là danh sách quốc gia trong **124 nhãn**.

## Kết quả tham chiếu

Trung bình **3 seed 406 / 407 / 408**, trên cùng **7.504 ảnh test đã che giao diện**:

| Chỉ số | Kết quả |
|---|---:|
| Top‑1 | **87,08%** |
| Top‑5 | **97,88%** |
| Macro‑F1 | **64,33%** |
| Macro‑F1 nhóm 1–19 ảnh | **41,21%** |
| Macro‑F1 nhóm 20–99 ảnh | **61,33%** |

Chi tiết từng seed, độ lệch chuẩn mẫu và hash split: [reference_metrics.json](results/reference_metrics.json).
Đây là kết quả GPU đã chạy và được kiểm chứng, được lưu làm mốc tham chiếu; không phải số đo mới từ các kiểm thử CPU khi đóng gói repo.
Ba seed là ba lần huấn luyện riêng; bảng lấy trung bình chỉ số, không ghép thành một ensemble.

## Phương pháp

1. Che các vùng giao diện GeoGuessr trên ảnh gốc; resize giữ tỷ lệ và letterbox thành **672 × 294** (rộng × cao).
2. Encoder StreetCLIP chính thức, cố định revision. Train warm-up cosine head trên embedding frozen trong **100 epoch**.
3. Gắn **LoRA rank 8, alpha 16** vào `q_proj` / `v_proj` của **2 block vision cuối**. Fine-tune LoRA và global head tối đa **6 epoch**.
4. Dùng chính encoder đã thích nghi đó để lấy global embedding và **4 crop E2**, mỗi crop rộng/cao 65% ảnh gốc, chồng lấn 30% kích thước ảnh gốc theo mỗi trục; crop được letterbox về **336 × 336**.
5. Train cosine head cục bộ tối đa **60 epoch**. Gộp điểm crop theo ứng viên bằng **log-mean-exp** và rerank đúng **5 quốc gia do global head chọn**.

Loss classifier là cross-entropy với logit adjustment theo tần suất **train**, τ = 0,5.
Khi suy luận, dùng logit thô. Epoch và hệ số rerank λ được chọn bằng Macro‑F1 validation.
Rerank giữ nguyên tập ứng viên Top‑5 nên Top‑5 accuracy của global head và bản rerank bằng nhau.

Thông số đầy đủ: [docs/METHOD.md](docs/METHOD.md).

## Dữ liệu và split

Repo chứa **metadata chia dữ liệu**, tại [metadata/split](metadata/split), và kiểm tra SHA256 từng ảnh:

| Phần | Số ảnh |
|---|---:|
| Train | 34.997 |
| Validation | 7.495 |
| Test | 7.504 |
| Tổng duy nhất | **49.996** |

Dataset ban đầu có 49.997 ảnh; một ảnh trùng byte đã được loại.
Đơn vị chia là nhóm tương đồng thị giác; tính độc lập theo GPS/panorama chưa được xác minh.
124 nhãn đều có train; 111 nhãn có test. 13 nhãn chỉ có một ảnh được giữ ở train.
Macro‑F1 lấy trung bình F1 trên **111 nhãn có test**, mỗi nhãn trọng số ngang nhau.
Nhóm 1–19 / 20–99 được xác định bằng tổng số ảnh duy nhất của lớp trong dataset.
F1 của mỗi lớp được tính từ toàn bộ confusion matrix, rồi mới lấy trung bình theo nhóm.

Ảnh và checkpoint được lưu ngoài Git. Đặt ảnh theo đúng tên/đường dẫn tương đối trong manifest, ví dụ:

```text
<work-root>/
  data/compressed_dataset/<country>/<image>
  models/
  cache/
  runs/
  project/                   # Repo này
    metadata/split/
    geofusion/
```

## Cài môi trường

Python **3.11+**. Huấn luyện cần PyTorch có CUDA; cấu hình tham chiếu dùng một GPU MIG 35GB.
Cài cặp PyTorch/torchvision phù hợp theo [hướng dẫn PyTorch](https://pytorch.org/get-started/locally/), sau đó:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m geofusion.prepare_features --validate-only
python -m pytest -q
```

Trên Windows, kích hoạt bằng `.venv\Scripts\Activate.ps1`.
Các lệnh nhiều dòng bên dưới dùng Bash (Ubuntu / WSL / HPC).
Các API Hugging Face được pin trong [pyproject.toml](pyproject.toml).

## Chạy ngay với checkpoint đã train

Không cần train lại hoặc tải dataset để dự đoán ảnh mới. Ba checkpoint được đính kèm tại
**[GitHub Release: StreetCLIP LoRA 672 + rerank](https://github.com/sleepyhead701/image-geolocation-research/releases/tag/streetclip-lora672-rerank-v1)**.
Repo và Release đều private: đăng nhập GitHub bằng tài khoản đã được cấp quyền truy cập repo.

Clone repo bằng tài khoản GitHub có quyền truy cập:

```bash
git clone https://github.com/sleepyhead701/image-geolocation-research.git
cd image-geolocation-research
```

Tạo/kích hoạt môi trường theo phần cài đặt và chạy `python -m pip install -e ".[test]"`.
Mở Release, tải ba file `streetclip_lora672_seed_406.pt`, `streetclip_lora672_seed_407.pt`,
`streetclip_lora672_seed_408.pt`, cùng `checkpoint_manifest.json` và `SHA256SUMS` vào thư mục `checkpoints/`.
Sau đó kiểm tra file và dự đoán:

```bash
python scripts/verify_checkpoints.py --directory checkpoints
python -m geofusion.predict --checkpoint checkpoints/streetclip_lora672_seed_406.pt --models-root models --image /path/to/image.jpg
```

Thay `/path/to/image.jpg` bằng đường dẫn ảnh của bạn. Nếu dùng Windows, ví dụ `--image "D:\Pictures\street.jpg"`.
CUDA được dùng khi có; thêm `--device cpu` để chạy trên CPU, chậm hơn GPU.
Lần đầu cần Internet để tải backbone StreetCLIP chính thức vào `models/`; các lần sau dùng cache.
Bundle Release chứa LoRA, hai classifier, 124 nhãn và λ đã chọn bằng validation; không chứa backbone hoặc ảnh dataset.
Output là Top‑5 quốc gia và điểm xếp hạng, không phải xác suất đã hiệu chỉnh.

Nếu đã cài GitHub CLI, có thể tải đủ năm file bằng lệnh sau (Bash hoặc PowerShell):

```bash
gh auth login
gh release download streetclip-lora672-rerank-v1 --repo sleepyhead701/image-geolocation-research --dir checkpoints --pattern "streetclip_lora672_seed_*.pt" --pattern "checkpoint_manifest.json" --pattern "SHA256SUMS"
```

Muốn chỉ tải một seed, tải checkpoint seed đó cùng hai file kiểm tra rồi dùng
`python scripts/verify_checkpoints.py --directory checkpoints --seed 406`.
Ví dụ chọn seed 406 để chạy, hoặc thay bằng 407/408. Mỗi file là một mô hình chạy độc lập;
bảng kết quả ở đầu README là trung bình ba seed, không phải ensemble.
Checksum, kích thước file và kết quả từng seed được ghi trong `checkpoint_manifest.json` của Release,
đồng thời lưu tại [results/checkpoint_manifest.json](results/checkpoint_manifest.json).

## Huấn luyện từ StreetCLIP pretrained gốc

Ví dụ đặt `ROOT` là thư mục chứa code và dữ liệu của riêng bạn. Chạy trong repo đã clone:

```bash
ROOT=/path/to/your/work-root
export HF_HOME="$ROOT/cache/huggingface"

# Bước 1: trích embedding frozen 672 × 294; dùng chung cho ba seed.
python -m geofusion.prepare_features \
  --root "$ROOT" --prepared metadata/split \
  --data-root "$ROOT/data/compressed_dataset" \
  --models-root "$ROOT/models" --output "$ROOT/cache/streetclip672"

# Bước 2: warm-up -> fine-tune LoRA -> train reranker -> test cho một seed.
python -m geofusion.train \
  --root "$ROOT" --prepared metadata/split \
  --data-root "$ROOT/data/compressed_dataset" \
  --models-root "$ROOT/models" --frozen-cache "$ROOT/cache/streetclip672" \
  --seed 406 --output "$ROOT/runs/streetclip672/seed_406"
```

Lặp lại bước 2 với seed 407 và 408, dùng thư mục output riêng.
Mỗi seed chỉ khởi tạo từ StreetCLIP pretrained chính thức và warm-up head mới.
Checkpoint và λ được chốt bằng validation trước khi chấm test.
Tải backbone lần đầu cần Internet; các lần sau dùng cache đã kiểm tra hash.

Nếu phiên bị ngắt, chạy lại đúng lệnh và giữ nguyên code/config/output để tiếp tục feature cache, warm-up head, LoRA và local head.
Đổi code/config thì dùng output/cache mới.

## Dự đoán ảnh mới

Sau train, mỗi seed xuất một bundle nhỏ `inference.pt` chứa LoRA, hai head, danh sách nhãn và λ đã chọn.
Backbone StreetCLIP được tham chiếu bằng revision/hash và tải riêng.
Bạn cũng có thể dùng bundle `inference.pt` đã xuất từ lần chạy trước của chính cấu hình này.

```bash
python -m geofusion.predict \
  --checkpoint "$ROOT/runs/streetclip672/seed_406/inference.pt" \
  --models-root "$ROOT/models" --image /path/to/image.jpg
```

Output gồm 5 quốc gia theo thứ tự và điểm logit kết hợp.
Các điểm này là **điểm xếp hạng chưa hiệu chỉnh xác suất**.

## Đánh giá lại checkpoint đã chốt

```bash
python -m geofusion.evaluate \
  --checkpoint "$ROOT/runs/streetclip672/seed_406/inference.pt" \
  --prepared metadata/split --data-root "$ROOT/data/compressed_dataset" \
  --models-root "$ROOT/models" --output "$ROOT/runs/replay_seed_406" --split test

python scripts/summarize_results.py \
  --runs "$ROOT/runs/streetclip672/seed_406" \
         "$ROOT/runs/streetclip672/seed_407" \
         "$ROOT/runs/streetclip672/seed_408" \
  --output "$ROOT/runs/streetclip672/summary"
```

Mỗi seed có metric, per-class F1, confusion matrix và dự đoán theo ảnh.
Script tổng hợp yêu cầu đủ ba seed khác nhau và cùng toàn bộ test; kết quả là `mean_std.json`.

## Chạy Slurm MIG 35GB

Có sẵn [hpc/train_mig35.sbatch](hpc/train_mig35.sbatch).
Hướng dẫn nộp và xem log: [docs/HPC.md](docs/HPC.md).
Script dùng các biến `GEO_ROOT`, `GEO_CODE_DIR`, `GEO_PYTHON` và `GEO_SEED`; không chứa địa chỉ SSH hay khóa truy cập cá nhân.

## Cấu trúc source

- `geofusion/train.py`: pipeline ba giai đoạn và xuất model bundle.
- `geofusion/streetclip_adapt.py`: LoRA và preprocessing global.
- `geofusion/streetclip_views.py`: letterbox và bốn crop.
- `geofusion/streetclip_lora_rerank.py`: cache có resume và train local head.
- `geofusion/streetclip_rerank.py`: pooling, rerank, validation selection.
- `geofusion/predict.py` / `evaluate.py`: inference và đánh giá checkpoint.
- `geobaseline/`: tiện ích I/O, split, che UI, metric và ghi checkpoint dùng chung.
- `scripts/`: audit ảnh gần trùng, chuẩn bị visual groups và tổng hợp ba seed.
- `tests/`: kiểm tra metric, split, Top‑5, resume và API encoder trên mô hình nhỏ.

Nguồn gốc các hàm và thay đổi đóng gói được ghi trong [source_provenance.json](results/source_provenance.json).
Source phát hành đã được tách khỏi các công cụ thí nghiệm cũ; khi tái lập, dùng cache/output mới để fingerprint khớp source hiện tại.

## Model upstream

- [StreetCLIP model card](https://huggingface.co/geolocal/StreetCLIP) — license pretrained **CC‑BY‑NC‑4.0**.
- Revision: `e3561ba2ad9bf14c9efd6b0092607b8497efbfea`.
- Haas, Alberti, Skreta: [Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization](https://arxiv.org/abs/2302.00275).

Trọng số backbone và ảnh dataset tuân theo điều kiện của nguồn cung cấp tương ứng.
