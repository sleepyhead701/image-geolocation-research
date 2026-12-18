**Tiếp tục sau khi Kaggle hết giờ ở epoch 18 — baseline EfficientNet-B0**

**Cập nhật:** nếu muốn tiếp tục đến **tối đa 30 epoch** với patience=5 và lịch LR mới, dùng `notebooks/kaggle_t4x2_resume.ipynb` theo [hướng dẫn resume 30 epoch](HUONG_DAN_RESUME_30_EPOCH.md). Các bước giữ nguyên 20 epoch dưới đây vẫn dành cho cách resume cũ.

Giữ lại kết quả đã huấn luyện. Một checkpoint đã lưu đầy đủ có thể dùng để đánh giá và dự đoán dù chưa chạy đủ 20 epoch. Trước khi chạy thêm, tải về toàn bộ output của lần chạy đang có. Đường dẫn dưới đây theo notebook đã cung cấp; thay nếu bạn đã đổi tên thư mục.

**1. Sao lưu trước.**

Tải cả thư mục `/kaggle/working/baseline124/` từ Output/files của lần chạy. Các thành phần quan trọng:

```text
baseline124/
  run/best.pt
  run/last.pt
  run/config.json
  run/history.csv
  run/history.json
  run/labels.json
  run/environment.json
  prepared/manifest.csv
  prepared/labels.json
  prepared/summary.json
  prepared/class_support.csv
```

`best.pt` là checkpoint tốt nhất theo validation Macro-F1. `last.pt` là checkpoint của epoch hoàn thành mới nhất, có optimizer/scheduler/scaler để resume. `prepared/` giữ cách chia tập và ánh xạ nhãn. Chỉ còn `best.pt` vẫn có thể chạy inference; đánh giá holdout còn cần bộ ảnh và prepared khớp fingerprint.

Nếu train đã dừng và notebook còn chạy được cell, tạo ZIP rồi tải ngay:

```python
from pathlib import Path
import os, shutil
from IPython.display import FileLink, display

WORK_DIR = Path('/kaggle/working/baseline124')
assert (WORK_DIR / 'run/best.pt').is_file(), 'Kiểm tra lại đường dẫn output'
archive = shutil.make_archive(
    '/kaggle/working/baseline124_recovery', 'zip', root_dir=WORK_DIR
)
os.chdir('/kaggle/working')
display(FileLink(Path(archive).name))
```

Nếu session đã dừng hẳn, tải các tệp còn thấy ở Output của chính lần chạy đó. Lưu output hiện có trước khi bắt đầu lần chạy mới. Save & Run All tạo một lần thực thi mới; không dùng nó chỉ để lấy checkpoint đã có. Tham khảo [Kaggle Notebooks](https://www.kaggle.com/docs/notebooks) và [Kaggle CLI về lưu phiên bản không chạy lại](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

**2. Kiểm tra checkpoint thực sự chứa epoch nào.**

Code lưu checkpoint sau khi cả train và validation hoàn tất, rồi mới in dòng JSON tổng kết epoch. Ảnh log epoch 18 kết thúc ở batch 547/547, chưa có JSON validation; chưa chứng minh đã lưu epoch 18. Nếu chưa lưu, epoch đang dở sẽ chạy lại khi resume.

Chạy cell sau trong môi trường có PyTorch, dùng đường dẫn thật của file:

```python
from pathlib import Path
import torch

RUN = Path('/kaggle/working/baseline124/run')
for name in ['best.pt', 'last.pt']:
    path = RUN / name
    if not path.is_file():
        print(name, ': không tìm thấy ở đường dẫn này')
        continue
    state = torch.load(path, map_location='cpu', weights_only=True)
    entry = state['history'][-1]
    print('\n', name)
    print('Epoch đã hoàn thành:', state['epoch'] + 1)
    print('Số nhãn đầu ra:', len(state['labels']))
    print('World size khi train:', state['world_size'])
    for key in ['val_macro_f1_supported', 'val_top1', 'val_top3', 'val_top5']:
        print(key, ':', entry[key])
    print('Manifest:', state['manifest_sha256'])
    print('Smoke checkpoint:', state.get('smoke_run', False))
    del state
```

Epoch trong checkpoint được lưu từ 0 nên phải cộng 1 khi đọc. Epoch tốt nhất có thể khác epoch mới nhất. Không suy chỉ số của `best.pt` từ dòng log epoch 17.

**3. Nếu session mới, khôi phục output trước khi đánh giá/resume.**

Gắn lại dataset ảnh, code, và kết quả đã lưu qua Add Input. Có thể dùng output notebook trước làm Input nếu nó đã được lưu, hoặc upload ZIP kết quả thành dataset. Chạy Cell 1–2 của notebook gốc để xác định DATA_ROOT/CODE_SOURCE và chuẩn bị code. Không chạy lại cell train từ đầu.

Nếu ZIP kết quả được Kaggle giải nén thành một thư mục chứa trực tiếp `run/` và `prepared/`, chèn cell sau trước Cell 3:

```python
from pathlib import Path
import shutil

# Thay bằng thư mục thực tế trong Input, chứa run/ và prepared/.
SAVED = Path('/kaggle/input/YOUR_SAVED_RESULTS')
assert (SAVED / 'run/best.pt').is_file()
assert (SAVED / 'prepared/manifest.csv').is_file()

# WORK_DIR, RUN, PREPARED, CODE_DIR đã được đặt ở Cell 2 notebook gốc.
for folder, target in [('run', RUN), ('prepared', PREPARED)]:
    if target.exists() and any(target.iterdir()):
        raise RuntimeError(f'{target} đã có dữ liệu; kiểm tra nguồn trước khi phục hồi')
    shutil.copytree(SAVED / folder, target, dirs_exist_ok=True)

if (RUN / 'config.json').is_file():
    shutil.copy2(RUN / 'config.json', CODE_DIR / 'configs/t4x2.json')
print('Đã phục hồi:', RUN, PREPARED)
```

Tiếp tục Cell 3. Prepared đã phục hồi nên cell này không chia lại dữ liệu. Nếu không có prepared trong output, dùng đúng bộ split đã dùng để train; evaluator sẽ kiểm tra fingerprint. Không sửa manifest hoặc bỏ qua kiểm tra khi gặp mismatch.

**4. Chọn chốt baseline hiện tại hoặc hoàn thành cấu hình 20 epoch trước khi xem test.**

Nếu chốt baseline hiện tại: bỏ qua Cell 4, chuyển sang đánh giá ở bước 5. Không cần đủ 20 epoch mới sử dụng được model.

Nếu muốn hoàn thành 20 epoch: ưu tiên resume `last.pt` và giữ nguyên hai GPU, config, code/preprocessing và prepared của run. Đặt trước Cell 4:

```python
RESUME = RUN / 'last.pt'
assert RESUME.is_file()
```

Chạy lại Cell 4. Nó sẽ thêm `--resume`; không bắt đầu lại epoch 1. Nếu `last.pt` chứa epoch 17 thì tiếp tục epoch 18; nếu chứa epoch 18 thì tiếp tục epoch 19. Early stopping vẫn áp dụng. Giữ `best.pt` cũ trong cùng run để không mất checkpoint tốt nhất trước đó.

Checkpoint và output phải nằm trong cùng thư mục run ghi được. Không resume trực tiếp từ `/kaggle/input` chỉ đọc. Code yêu cầu cấu hình khớp hoàn toàn, nên không đổi số epoch, batch hoặc learning rate khi resume run này. Một thí nghiệm mới có cấu hình khác cần thư mục run khác.

Chốt lựa chọn dựa trên validation và kế hoạch huấn luyện; không dùng điểm test để quyết định train thêm/chọn epoch.

**5. Đánh giá `best.pt`, xuất báo cáo và tải kết quả.**

Có thể chạy Cell 5 của notebook gốc với hai GPU sau khi các biến và dữ liệu đã sẵn sàng. Hoặc chạy evaluator bằng một tiến trình/GPU như dưới đây; đánh giá không yêu cầu cùng world size với lúc train:

```python
import json, subprocess, sys

# Các biến này lấy từ Cell 2/3 của notebook gốc.
EVAL_DIR = WORK_DIR / 'test_best_saved'
subprocess.run([
    sys.executable, '-u', '-m', 'geobaseline.evaluation',
    '--data-root', str(DATA_ROOT),
    '--prepared', str(PREPARED),
    '--checkpoint', str(RUN / 'best.pt'),
    '--split', 'test',
    '--output', str(EVAL_DIR),
], cwd=str(CODE_DIR), check=True)

metrics = json.loads((EVAL_DIR / 'metrics.json').read_text())
for key in ['checkpoint_epoch', 'samples', 'evaluated_labels', 'num_output_labels',
            'macro_f1_supported', 'top1_accuracy', 'top3_accuracy', 'top5_accuracy']:
    print(key, ':', metrics[key])
```

Chọn tên EVAL_DIR mới nếu thư mục đó đã có kết quả. Không đặt `--max-batches` cho đánh giá đầy đủ. Nếu gắn đúng bộ split đã cung cấp, kỳ vọng `samples=7502`, `evaluated_labels=111`, `num_output_labels=124`, `partial_evaluation=false`, `smoke_checkpoint=false`.

Tệp sinh ra gồm `metrics.json`, `per_class.csv`, `confusion_matrix.csv/png`, `confused_pairs.csv`, `predictions.csv`. Chạy Cell 6 notebook gốc để đóng gói toàn bộ WORK_DIR, hoặc chạy lại cell ZIP ở bước 1 với tên mới. Tải về ZIP và giữ bản code/notebook tương ứng.

Để phân tích baseline, cung cấp `test_best_saved/metrics.json`, `test_best_saved/per_class.csv` và `run/history.csv`. Không cần gửi lại dataset hoặc checkpoint lớn chỉ để đọc điểm.

**Cách đọc ảnh log đã gửi.**

Ở epoch 17, validation Top-1 khoảng 64,35%, Top-3 83,17%, Top-5 88,90%; Macro-F1 khoảng 0,3432 trên 106 nhãn có validation. Đây là điểm validation của epoch 17, chưa phải kết quả test và chưa xác nhận là điểm `best.pt`. Cần xem từng lớp/nhóm lớp vì dữ liệu mất cân bằng. Train weighted loss và validation unweighted NLL dùng cách tính khác nhau, không so trực tiếp hai trị số đó để kết luận overfitting.
