# Chạy baseline CS406 trên Kaggle T4 × 2

Hướng dẫn này dành cho notebook mới có các biến `CODE_SOURCE`, `DATA_ROOT`, `PREPARED_SOURCE` và sáu code cell được đánh số. Tải lại notebook/code ZIP mới nếu bạn đã tải bản dùng biến `CODE_ZIP` trước đây.

## 1. Chuẩn bị bốn thành phần trên máy

1. `notebooks/kaggle_t4x2.ipynb`: notebook để import.
2. `dist/geoguessr_baseline.zip`: mã nguồn, config, script.
3. `dist/baseline124_splits.zip`: manifest đã chia sẵn; khuyên dùng để cả nhóm cùng split.
4. Bộ ảnh `compressed_dataset/`: khoảng 7,18 GB, chứa 124 thư mục quốc gia/vùng lãnh thổ.

Hai ZIP nhỏ **không chứa ảnh**. Bạn cần upload cả bộ ảnh hoặc gắn đúng dataset tương ứng đã có trên Kaggle.

Nếu muốn đóng gói bộ ảnh thành một ZIP64 để upload, mở PowerShell và chạy từ workspace:

```powershell
Set-Location F:\geoguessr
python scripts\package_images.py --data-root compressed_dataset --output dist\geoguessr_images.zip
```

Script chỉ đóng gói, không recompress JPEG; ZIP sẽ vẫn khoảng 7,18 GB. Cây trong ZIP là `compressed_dataset/Japan/...`, `compressed_dataset/Thailand/...`. Script không thay thế tệp ZIP đã có: nếu lần trước bị gián đoạn, chọn tên output mới để chạy lại.

## 2. Upload lên Kaggle

Vào [Kaggle Datasets](https://www.kaggle.com/datasets) → **New Dataset**, lần lượt tạo ba dataset riêng:

| Tên gợi ý | Upload |
|---|---|
| CS406 GeoGuessr Images | `geoguessr_images.zip` hoặc thư mục `compressed_dataset` |
| CS406 GeoGuessr Baseline Code | `geoguessr_baseline.zip` |
| CS406 GeoGuessr Splits | `baseline124_splits.zip` |

Chọn quyền riêng tư phù hợp; có thể dùng Private cho công việc nhóm. Chờ xử lý xong mỗi dataset. Kaggle cho biết archive ZIP upload qua giao diện Dataset được giải nén để dùng trong notebook; vì vậy không cần cố tìm lại file `.zip` nếu bạn thấy các thư mục/tệp bên trong. Notebook mới nhận cả hai dạng. [Tài liệu Kaggle Datasets](https://www.kaggle.com/docs/datasets).

## 3. Import notebook và gắn Input

- Tạo **New Notebook**, chọn **File → Import Notebook**, upload `kaggle_t4x2.ipynb`.
- Đặt tên, ví dụ `CS406 GeoGuessr Baseline 124`.
- Ở phần **Input**, bấm **Add Input**, tìm và gắn cả ba dataset vừa tạo.
- Chưa chạy Run All ở lần thiết lập đầu tiên; chạy từng cell để kiểm tra đường dẫn và ảnh mask.

Các nguồn dữ liệu được gắn từ Input của notebook theo [hướng dẫn Kaggle Notebooks](https://www.kaggle.com/docs/notebooks).

## 4. Chọn GPU và Internet

Trong **Settings / Session options** của notebook:

- Accelerator: **GPU T4 x2**.
- Internet: **On** để cài package và tải trọng số ImageNet lần đầu.
- Ngôn ngữ: Python.

Nếu T4 x2 bị vô hiệu hóa, xem thông báo tài khoản/quota mà Kaggle hiển thị; notebook cần hai GPU hiển thị để chạy cấu hình hiện tại. [Hướng dẫn GPU trên Kaggle của NVIDIA](https://docs.nvidia.com/datascience/deployment/26.10/platforms/kaggle/index.html).

## 5. Chạy Cell 1 để lấy đúng đường dẫn

Cell 1 in các thư mục/tệp ứng viên trong `/kaggle/input`. Nó tìm thư mục ảnh dựa vào các thư mục nhãn, thư mục code qua `geobaseline/train.py`, và thư mục split qua `manifest.csv`/`summary.json`.

Ví dụ đầu ra, chỉ để minh họa:

```text
DATA_ROOT = '/kaggle/input/cs406-geoguessr-images/compressed_dataset'
CODE_SOURCE = '/kaggle/input/cs406-geoguessr-baseline-code'
PREPARED_SOURCE = '/kaggle/input/cs406-geoguessr-splits'
```

Đường dẫn tài khoản bạn có thể có thêm cấp thư mục hoặc tên khác. Dùng đúng kết quả được in, không suy đường dẫn chỉ từ tên dataset. Nếu có nhiều kết quả, chọn ba nguồn đúng vừa upload. Nếu không có DATA_ROOT thì kiểm tra Input đã được gắn và bộ ảnh đã được giải nén thành thư mục.

## 6. Sửa và chạy Cell 2

Thay ba biến ở đầu Cell 2 bằng kết quả thật:

```python
CODE_SOURCE = Path('/kaggle/input/cs406-geoguessr-baseline-code')
DATA_ROOT = Path('/kaggle/input/cs406-geoguessr-images/compressed_dataset')
PREPARED_SOURCE = Path('/kaggle/input/cs406-geoguessr-splits')
```

- `CODE_SOURCE`: thư mục chứa trực tiếp `geobaseline/`, `configs/`, `requirements.txt`, hoặc ZIP code còn nguyên.
- `DATA_ROOT`: thư mục chứa trực tiếp `Japan/`, `Vietnam/`, `United States/` và các nhãn còn lại; không phải một thư mục quốc gia đơn lẻ hoặc tệp ZIP ảnh.
- `PREPARED_SOURCE`: thư mục chứa trực tiếp `manifest.csv`, `summary.json`, `labels.json`, hoặc ZIP split còn nguyên. Chỉ đặt `None` khi muốn notebook tự chuẩn bị/chia lại từ ảnh.

Giữ nguyên các biến còn lại khi chạy lần đầu:

```python
CODE_DIR = Path('/kaggle/working/geoguessr')
WORK_DIR = Path('/kaggle/working/baseline124')
PREPARED = WORK_DIR / 'prepared'
RUN = WORK_DIR / 'run'
RESUME = None
```

Chạy Cell 2. Nó sao chép code vào working, cài dependencies và kiểm tra GPU. Kết quả phải in hai tên GPU T4. Nếu chỉ có một GPU, quay lại settings; không bỏ qua assertion để tiếp tục huấn luyện 2 tiến trình.

Có thể kiểm tra bằng một cell phụ:

```python
import torch
print(torch.cuda.is_available(), torch.cuda.device_count())
print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
```

## 7. Chạy Cell 3: split và tiền xử lý

Nếu `PREPARED_SOURCE` đã đặt, notebook sao chép/giải nén manifest có sẵn. Nếu là `None`, nó đọc toàn bộ ảnh, hash/giải mã, loại trùng byte và chia tập; thao tác này lâu hơn.

Với đúng dataset và split đã cung cấp, mong đợi:

| | Train | Val | Test |
|---|---:|---:|---:|
| Ảnh | 34.997 | 7.497 | 7.502 |
| Nhãn có ảnh | 124 | 106 | 111 |

Nếu số lượng khác, kiểm tra dataset/phiên bản trước khi train. Dùng split có sẵn yêu cầu ảnh tương ứng vẫn giữ đúng tên/thư mục. Bạn có thể kiểm tra tất cả đường dẫn mà không đọc pixel:

```python
import csv
with (PREPARED / 'manifest.csv').open(encoding='utf-8') as f:
    missing = [r['relative_path'] for r in csv.DictReader(f)
               if not (DATA_ROOT / r['relative_path']).is_file()]
assert not missing, missing[:10]
print('Đủ tất cả đường dẫn trong manifest')
```

Cell 3 hiển thị ảnh train trước/sau: bên phải che giao diện GeoGuessr và giữ tỷ lệ ảnh khi resize/padding. Mask vùng mũi tên khá bảo thủ và che một phần cảnh đường; đây là giới hạn đã ghi rõ của baseline. Không dùng ảnh test để điều chỉnh phương pháp.

## 8. Kiểm tra cấu hình và chạy Cell 4

Khuyên chạy một smoke check hai GPU trước để kiểm tra cả pha mở backbone, vì phiên NCCL/T4 x2 chưa được xác minh trên máy phát triển. Chèn cell sau sau Cell 3, chạy một lần:

```python
run([sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
     '--nproc_per_node=2', '-m', 'geobaseline.train',
     '--data-root', DATA_ROOT, '--prepared', PREPARED,
     '--config', CODE_DIR / 'configs/smoke.json',
     '--output', '/kaggle/working/smoke_ddp',
     '--max-train-batches', '3', '--max-val-batches', '2'])
```

Nếu cả `head only` và `fine tune` hoàn tất thì tiếp tục Cell 4 với config chính; không dùng checkpoint/điểm của smoke làm kết quả đồ án. Nếu chạy lại smoke, chọn thư mục output mới hoặc resume đúng checkpoint smoke.

Mặc định `configs/t4x2.json`: EfficientNet-B0 pretrained, 124 đầu ra, input 512×256, FP16, batch 32/GPU, 20 epoch tối đa; 2 epoch đầu chỉ học classifier, sau đó fine-tune. Dừng sớm sau 5 epoch không cải thiện validation Macro-F1.

Nếu muốn giảm batch ngay từ đầu, chèn cell này **sau Cell 3, trước khi chạy Cell 4**:

```python
config_path = CODE_DIR / 'configs/t4x2.json'
cfg = json.loads(config_path.read_text())
cfg['batch_size'] = 16
cfg['accumulation_steps'] = 2
config_path.write_text(json.dumps(cfg, indent=2))
```

Trên hai GPU, effective batch vẫn 64. Không sửa trực tiếp config của một run đã train rồi resume; dùng run mới nếu đổi batch hoặc các hyperparameter khác. Riêng kéo dài giới hạn từ 20 lên 30 epoch đã có hỗ trợ tường minh trong notebook `notebooks/kaggle_t4x2_resume.ipynb`; xem [hướng dẫn resume 30 epoch](HUONG_DAN_RESUME_30_EPOCH.md).

Chạy Cell 4. Log đầu nên có:

```text
Device=cuda:0, processes=2, labels=124, effective batch=64
Epoch 1/20 (head only)
...
Epoch 3/20 (fine tune)
```

Log epoch có `train_weighted_loss`, `val_macro_f1_supported`, `val_top1`, `val_top3`, `val_top5`, `optimizer_steps`, `skipped_amp_steps`. Chỉ số nằm trong khoảng 0–1. Chưa có benchmark thời gian thực tế trên T4 x2 nên không hứa số phút/epoch; dùng vài epoch đầu để ước lượng.

Sau mỗi epoch có `run/last.pt`; `run/best.pt` là checkpoint tốt nhất theo validation Macro-F1. Chờ `Training finished...` trước khi chạy cell đánh giá. Không chạy lại Cell 4 như một run mới trong cùng thư mục đã có output.

## 9. Chạy Cell 5: đánh giá

Cell 5 nạp `best.pt`, kiểm tra nhãn/split/preprocessing, đánh giá test bằng hai tiến trình. Với manifest đã cung cấp, báo cáo đầy đủ cần có:

```text
samples: 7502
evaluated_labels: 111
num_output_labels: 124
```

Các con số accuracy/F1 phải lấy từ chính run của bạn; không dùng kết quả smoke trên máy phát triển. Có 13 nhãn không có test độc lập nên không thể tuyên bố đã đánh giá đủ cả 124.

Kết quả ở `WORK_DIR/test/`:

| File | Dùng để làm gì? |
|---|---|
| `metrics.json` | Điểm tổng thể và theo nhóm số lượng ảnh, độ phủ nhãn |
| `per_class.csv` | F1/recall từng nhãn, để trống khi không có test |
| `confusion_matrix.png` | Hình ma trận nhầm lẫn |
| `confused_pairs.csv` | Các cặp quốc gia hay bị nhầm |
| `predictions.csv` | Dự đoán cho từng ảnh |

Muốn xem lại kết quả, đọc các tệp đã sinh. Chạy lại cell đánh giá vào `test/` có sẵn sẽ bị từ chối để tránh ghi đè; khi cần chạy lại thật sự, đổi sang thư mục output mới như `test_rerun/`.

## 10. Chạy Cell 6 và tải checkpoint

Cell cuối tạo `/kaggle/working/baseline124_results.zip` và hiện liên kết tải. Bấm liên kết; nếu không tải được trong notebook, tìm tệp này trong phần Output/files và dùng nút Download.

ZIP gồm:

```text
prepared/                  # Giữ đúng manifest để tái lập
run/best.pt                # Dùng đánh giá và dự đoán
run/last.pt                # Dùng tiếp tục huấn luyện
run/config.json
run/labels.json
run/history.csv
run/environment.json
test/metrics.json
test/per_class.csv
test/confusion_matrix.png
...
```

Giữ cả ZIP kết quả, code ZIP và notebook. Một mình `best.pt` đủ chứa trọng số/config/label mapping cho inference bằng code tương ứng, nhưng manifest và báo cáo cần thiết để tái lập đánh giá đồ án.

## 11. Lưu notebook và output trước khi kết thúc session

Kaggle phân biệt **Quick Save** với **Save & Run All**; loại sau tạo session mới và chạy lại từ đầu. Sau một lần train tương tác hoàn tất, tải ZIP trực tiếp trước, rồi Quick Save với tùy chọn lưu output nếu giao diện có. Không bấm Save & Run All chỉ để lấy checkpoint đã train vì đó là một lần thực thi khác. [Tài liệu phiên bản notebook](https://www.kaggle.com/docs/notebooks).

Nếu muốn chạy chính thức ở background ngay từ đầu: sau khi kiểm tra đường dẫn, preview và config, dùng Save & Run All và theo dõi phiên bản đó đến khi hoàn tất; tải output của chính phiên bản đã chạy. Không mở thêm một phiên train trùng chỉ để theo dõi.

Tệp dưới `/kaggle/working` cần được tải/lưu output; không chỉ dựa vào trạng thái “Draft saved”. Khi ZIP kết quả đã có, xác nhận file đã tải được về máy rồi mới kết thúc session.

## 12. Nếu session bị ngắt

Nếu `/kaggle/working/baseline124/run/last.pt` còn tồn tại, đặt `RESUME = RUN / 'last.pt'` và chạy lại cell train với đúng config cũ. Mỗi checkpoint lưu sau một epoch; phần epoch đang dở phải chạy lại.

Nếu session đã mất working: cần có bản checkpoint/output đã lưu. Upload ZIP kết quả trước đó thành một dataset riêng, gắn Input rồi phục hồi **run và prepared** vào working. Không thể khôi phục phần huấn luyện chưa từng được lưu.

Ví dụ nếu Kaggle đã giải nén ZIP kết quả thành một thư mục có trực tiếp `run/` và `prepared/`, chạy cell phục hồi sau Cell 2 và trước Cell 3:

```python
saved = Path('/kaggle/input/YOUR_SAVED_RESULTS')  # Thư mục chứa run/ và prepared/
assert (saved / 'run/last.pt').is_file()
shutil.copytree(saved / 'run', RUN, dirs_exist_ok=True)
shutil.copytree(saved / 'prepared', PREPARED, dirs_exist_ok=True)
shutil.copy2(RUN / 'config.json', CODE_DIR / 'configs/t4x2.json')
RESUME = RUN / 'last.pt'
```

Chạy Cell 3 rồi Cell 4. Dùng lại hai GPU và cùng code/preprocessing. Phải copy checkpoint vào `RUN` ghi được trước khi resume; không truyền trực tiếp checkpoint nằm dưới Input chỉ đọc vì trainer yêu cầu output cùng thư mục với checkpoint.

## Lỗi thường gặp

| Lỗi | Cách xử lý |
|---|---|
| Không tìm thấy ZIP code | Kaggle có thể đã giải nén; chọn CODE_SOURCE là thư mục chứa geobaseline/ |
| Không tìm thấy ảnh | DATA_ROOT sai cấp, chưa giải nén ảnh, hoặc dataset không khớp manifest |
| Expected 124 label folders | Trỏ DATA_ROOT thẳng vào thư mục chứa đủ 124 nhãn |
| Bật GPU T4 x2 | Kiểm tra Settings và số GPU; notebook yêu cầu 2 |
| Download weights / pip lỗi mạng | Bật Internet, xem log; giữ cặp torch/torchvision CUDA tương thích |
| CUDA out of memory | Dừng run, đặt batch 16 + accumulation 2; tạo thư mục run mới khi đổi config |
| Run output is not empty | Resume bằng last.pt với config cũ hoặc đổi WORK_DIR cho thí nghiệm mới |
| Config/split mismatch | Dùng lại config.json và prepared/ của checkpoint, không chia lại tập |
| ChildFailedError | Đọc traceback xuất hiện trước thông báo tổng kết này |
| Chỉ thiếu tài nguyên GPU | Theo thông báo/quota thực tế của Kaggle; không có bảo đảm T4 x2 luôn sẵn |

Đã kiểm tra code và notebook ở máy phát triển với GPU đơn; chưa xác minh trực tiếp phiên NCCL/T4 x2 trên tài khoản Kaggle. Khi chạy lần đầu, giữ log nếu có lỗi để xác định đúng bước cần sửa.
