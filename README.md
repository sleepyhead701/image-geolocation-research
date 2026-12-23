# Street-Level Image Geolocation with StreetCLIP and LoRA

**65.73% Macro-F1 · 87.82% Top-1 · 98.20% Top-5** on 7,504 GeoGuessr test images, averaged over three independent training runs.

Mô hình dự đoán quốc gia hoặc vùng lãnh thổ từ một ảnh đường phố. StreetCLIP kết hợp LoRA học cách phân biệt **124 nhãn** trên dữ liệu lệch lớp. Mô hình dùng toàn ảnh để chọn 10 ứng viên, kết hợp thêm thông tin từ bốn vùng ảnh chồng lấn và các patch trên toàn ảnh, rồi trả về năm nhãn có điểm cao nhất.

[Phương pháp](docs/METHOD.md) · [Cấu hình](configs/full_train.json) · [Huấn luyện](geofusion/full_train.py) · [Xếp hạng](geofusion/top10.py) · [Kết quả](results/reference_metrics.json)

**[Hồ sơ viết paper](paper/README.md)** · [Benchmark](paper/tables/benchmark.csv) · [Thí nghiệm sau báo cáo](paper/tables/after_report.csv) · [Lịch sử Slurm](paper/tables/slurm.csv) · [Slide](paper/archive/output/GeoGuessr_StreetCLIP_XAI_20261211/GeoGuessr_StreetCLIP.pdf)

## Kết quả trên GeoGuessr

| Chỉ số (%) | Seed 406 | Seed 407 | Seed 408 | Trung bình ± độ lệch chuẩn mẫu |
|---|---:|---:|---:|---:|
| **Macro-F1** | 65,39 | 65,90 | 65,90 | **65,73 ± 0,29** |
| Top-1 accuracy | 87,77 | 87,98 | 87,73 | 87,82 ± 0,14 |
| Top-3 accuracy | 96,39 | 96,46 | 96,36 | 96,40 ± 0,05 |
| Top-5 accuracy | 98,27 | 98,21 | 98,11 | 98,20 ± 0,08 |
| Weighted-F1 | 87,82 | 87,88 | 87,74 | 87,81 ± 0,07 |

Ba seed được huấn luyện và đánh giá riêng trên cùng split. Bảng lấy trung bình chỉ số từ các giá trị chưa làm tròn. Macro-F1 tính trên **111 nhãn có ảnh test**. Top-5 đo tỷ lệ nhãn đúng trong **năm kết quả cuối** sau khi xếp hạng lại.

### Kiểm tra kết quả trong một lệnh

Chạy từ thư mục gốc của repo với Python 3.11 trở lên. Bước này chỉ cần thư viện chuẩn của Python.

```bash
python scripts/verify_results.py
```

Script kiểm tra mã SHA-256 của manifest và [bảng số đếm theo lớp](results/class_counts.csv), sau đó tính lại năm chỉ số chính và Macro-F1 của hai nhóm ít ảnh. Nhóm 1–19 ảnh nguồn đạt 42,60% trên 24 nhãn có tổng cộng 36 ảnh test. Nhóm 20–99 đạt 63,09% trên 31 nhãn với 269 ảnh test.

Các số liệu đến từ thí nghiệm GPU đã thực hiện. Khi đóng gói mã nguồn, bước xếp hạng đã được kiểm tra lại trên điểm số lưu sẵn. Cả năm nhãn trả về đều khớp ở 22.512 lượt dự đoán. Việc kiểm tra số đếm và chạy lại bước xếp hạng không bao gồm huấn luyện lại trên GPU.

## Phương pháp

1. **Tiền xử lý.** Che giao diện GeoGuessr, giữ tỷ lệ ảnh và đệm viền thành 672 × 294 pixel. Tạo bốn crop chồng lấn, mỗi crop được đưa về 336 × 336 pixel.
2. **Huấn luyện.** Khởi tạo cosine classifier trên đặc trưng cố định. Fine-tune LoRA trên các phép chiếu Q/V của hai block cuối, gộp LoRA vào encoder, đóng băng encoder rồi học lại classifier. Dùng EMA khi fine-tune và học lại classifier. Logit adjustment dựa trên tần suất lớp trong tập train.
3. **Kết hợp đặc trưng.** Điểm toàn ảnh `G` chọn 10 ứng viên. Nhánh crop gộp điểm riêng cho từng quốc gia bằng log-mean-exp để tạo `L`. Nhánh [uniform dense](geofusion/uniform_dense.py) lấy trung bình đặc trưng các patch hợp lệ, bỏ vùng đệm và giao diện, để tính `D`.
4. **Xếp hạng.** Tính `S = G + λL + βD` cho 10 ứng viên và giữ năm nhãn đứng đầu. Các hệ số được chọn theo từng seed trên validation. [Bảng so sánh số ứng viên](results/validation_selection.json) ghi lại lý do chọn Top-10.

## Dữ liệu và cài đặt

[Metadata của split](metadata/split) gồm **49.996 ảnh duy nhất** sau khi loại một ảnh trùng byte. Tập train có 34.997 ảnh, validation có 7.495 ảnh và test có 7.504 ảnh. Các ảnh tương đồng về thị giác được xếp nhóm trước khi chia. Tính độc lập theo vị trí GPS hoặc panorama chưa được xác minh.

Repo không chứa ảnh gốc. Để huấn luyện hoặc đánh giá từ ảnh, đặt dữ liệu dưới `data/compressed_dataset/` theo cột `relative_path` của [manifest](metadata/split/manifest.csv). Khi đọc dữ liệu, mã nguồn đối chiếu ảnh với SHA-256 đã lưu.

Dùng Python 3.11+ và bản PyTorch phù hợp với CUDA để huấn luyện. Các lệnh sau chạy từ thư mục gốc của bản clone.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[test]"
python -m geofusion.prepare_features --validate-only
python -m pytest -q
```

Trên PowerShell, kích hoạt môi trường bằng `.venv\Scripts\Activate.ps1`. Lệnh `--validate-only` kiểm tra metadata. Các kiểm thử chạy được trên CPU với mô hình nhỏ và dữ liệu thử nghiệm.

## Huấn luyện và đánh giá

Tải StreetCLIP theo revision đã cố định và tạo cache dùng chung một lần. Sau đó chạy lần lượt ba seed trong Bash hoặc xem [hướng dẫn Slurm](docs/HPC.md).

```bash
set -e
python -m geofusion.prepare_features
for seed in 406 407 408; do
  python -m geofusion.full_train --seed "$seed"
  python -m geofusion.full_eval verify --seed "$seed"
  python -m geofusion.full_eval evaluate --seed "$seed"
done
python scripts/summarize_results.py \
  --runs runs/full_train/seed_406 runs/full_train/seed_407 runs/full_train/seed_408 \
  --output runs/full_train/summary
```

Mỗi seed lưu `base.pt`, `uniform.pt` và `validation.json` tại `runs/full_train/seed_<seed>/`. Bước đánh giá ghi báo cáo vào `test/` của seed đó và từ chối ghi đè thư mục đã có dữ liệu. Có thể chỉ định một thư mục mới bằng `--output`. Kết quả tổng hợp nằm trong `runs/full_train/summary/mean_std.json`.

### Dự đoán một ảnh

Khi đã có cặp trọng số cùng seed, dùng [lệnh dự đoán](geofusion/full_eval.py) với đường dẫn ảnh của bạn.

```bash
python -m geofusion.full_eval predict --seed 406 --image example.jpg
```

Nếu lưu cặp trọng số ở nơi khác, thêm `--run /path/to/seed_406`. Lệnh `verify` kiểm tra seed, thứ tự nhãn và liên kết SHA-256 giữa hai tệp. Chỉ thêm `--reference` khi cần đối chiếu đúng từng byte với [sáu checkpoint của thí nghiệm gốc](results/full_train_checkpoints.json).

**Trọng số và phiên bản.** Repo cung cấp mã nguồn, cấu hình, số đếm và mã kiểm tra của bản 65,73%. Sáu tệp gốc đã được lưu trong [hồ sơ nghiên cứu](paper/checkpoints). Ví dụ, thêm `--run paper/checkpoints/seed_406 --reference` vào lệnh dự đoán seed 406 để dùng đúng cặp đã kiểm tra. [Release v1](https://github.com/sleepyhead701/image-geolocation-research/releases/tag/streetclip-lora672-rerank-v1) dành cho [baseline cũ 64,33%](results/v1/reference_metrics.json), chỉ xếp lại năm ứng viên. Checkpoint v1 không tương thích với lệnh `full_eval`. Xem [mã nguồn và hướng dẫn v1](https://github.com/sleepyhead701/image-geolocation-research/tree/b1d55f448c1f18e9efdbf35a8d0e7b2670330ca0) để sử dụng bản đó.

## Web demo cục bộ (baseline v1)

Web demo trong nhánh này chạy **checkpoint LoRA672 v1**, chọn năm ứng viên từ toàn ảnh rồi xếp lại bằng bốn crop. Các chỉ số 65,73% và pipeline Top-10 ở đầu README thuộc mô hình v2; web demo không dùng checkpoint v2.

Tải `streetclip_lora672_seed_406.pt` từ [release v1](https://github.com/sleepyhead701/image-geolocation-research/releases/tag/streetclip-lora672-rerank-v1) vào `checkpoints/`. Đặt ảnh GeoGuessr 50K tại `data/compressed_dataset/` như phần dữ liệu ở trên để dùng ba ca mẫu. Tải backbone StreetCLIP đã ghim revision vào `models/`:

```bash
python -c "from pathlib import Path; from geofusion.foundation_backbones import download_model; download_model('streetclip', Path('models'))"
python -m geofusion.demo_app --checkpoint checkpoints/streetclip_lora672_seed_406.pt --models-root models --data-root data/compressed_dataset --prepare
python -m geofusion.demo_app --checkpoint checkpoints/streetclip_lora672_seed_406.pt --models-root models --data-root data/compressed_dataset
```

`--prepare` tính sẵn kết quả cho ba ảnh test trong `demo/cases.json`; mỗi ảnh được đối chiếu SHA-256 với manifest. Mở `http://127.0.0.1:8765/` nếu trình duyệt không tự mở. Nút **Chạy mô hình** suy luận lại ca đang chọn từ checkpoint. Mục **Ảnh của bạn** nhận JPEG, PNG hoặc WebP (tối đa 12 MB, 20 triệu pixel), hiện ảnh để kiểm tra rồi mới chạy. Ảnh tải lên không bị che vùng GeoGuessr, không có nhãn đúng để đối chiếu, và không được lưu vào manifest hay cache ca mẫu. Trên CPU, một lần suy luận có thể mất khoảng một phút.

## Mô hình gốc

[StreetCLIP](https://huggingface.co/geolocal/StreetCLIP) · revision `e3561ba2ad9bf14c9efd6b0092607b8497efbfea` · [Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization](https://arxiv.org/abs/2302.00275).

Trọng số pretrained StreetCLIP sử dụng giấy phép CC-BY-NC-4.0. Dữ liệu ảnh tuân theo điều kiện của nguồn cung cấp.
