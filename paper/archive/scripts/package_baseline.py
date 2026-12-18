"""Create a Kaggle notebook and portable ZIPs; never include source images."""
from pathlib import Path
import hashlib
import json
import zipfile

from make_resume_notebook import main as make_resume_notebook

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, text):
    result = {"id": hashlib.sha256((kind + text).encode()).hexdigest()[:12],
              "cell_type": kind, "metadata": {}, "source": text.strip().splitlines(keepends=True)}
    if kind == "code":
        result.update(execution_count=None, outputs=[])
    return result


cells = [
    cell("markdown", """
# CS406: baseline 124 nhãn trên Kaggle T4 × 2

1. Bật **GPU T4 x2** và Internet. Upload code ZIP và dataset vào Kaggle Input.
2. Sửa đường dẫn ở cell dưới. ZIP và thư mục Kaggle đã giải nén đều được hỗ trợ.
3. Có thể upload manifest chuẩn bị sẵn để dùng đúng split đã kiểm tra tại workspace.
4. Chạy prepare, xem mask, rồi train và đánh giá checkpoint đã chọn.
5. Lưu phiên bản notebook/tải ZIP kết quả để giữ checkpoint sau khi session kết thúc.

Lớp quá ít ảnh được xử lý riêng; 124 đầu ra không đồng nghĩa cả 124 lớp đều có test.
"""),
    cell("code", """
# Cell 1: in các đường dẫn thực tế; không cần đoán slug hoặc prefix của Kaggle.
from pathlib import Path
import os

for parent, directories, files in os.walk('/kaggle/input'):
    parent = Path(parent)
    if {'Japan', 'Vietnam', 'United States'}.issubset(set(directories)):
        print('DATA_ROOT =', repr(str(parent)))
        directories[:] = []  # Không cần đi qua gần 50.000 ảnh
    elif (parent / 'geobaseline/train.py').is_file():
        print('CODE_SOURCE =', repr(str(parent)))
        directories[:] = []
    elif {'manifest.csv', 'summary.json'}.issubset(set(files)):
        print('PREPARED_SOURCE =', repr(str(parent)))
        directories[:] = []
    else:
        for name, variable in [('geoguessr_baseline.zip', 'CODE_SOURCE'),
                               ('baseline124_splits.zip', 'PREPARED_SOURCE')]:
            if name in files:
                print(variable, '=', repr(str(parent / name)))
"""),
    cell("code", """
# Cell 2: sửa ba đường dẫn từ kết quả Cell 1, rồi chạy cài đặt/kiểm tra GPU.
from pathlib import Path
import json, os, shutil, subprocess, sys, zipfile

CODE_SOURCE = Path('/kaggle/input/YOUR_CODE')  # Folder chứa geobaseline/, hoặc tệp ZIP còn nguyên
DATA_ROOT = Path('/kaggle/input/YOUR_DATASET/compressed_dataset')
PREPARED_SOURCE = None  # Folder chứa manifest.csv/summary.json, hoặc tệp ZIP; khuyên dùng split có sẵn
CODE_DIR = Path('/kaggle/working/geoguessr')
WORK_DIR = Path('/kaggle/working/baseline124')
PREPARED = WORK_DIR / 'prepared'
RUN = WORK_DIR / 'run'
RESUME = None  # Khi tiếp tục: RUN / 'last.pt', giữ nguyên config và world size

assert CODE_SOURCE.exists(), f'Sửa CODE_SOURCE: {CODE_SOURCE}'
assert DATA_ROOT.is_dir(), f'Sửa DATA_ROOT: {DATA_ROOT}'
CODE_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
if not (CODE_DIR / 'geobaseline/train.py').is_file():
    if CODE_SOURCE.is_dir():
        assert (CODE_SOURCE / 'geobaseline/train.py').is_file(), 'CODE_SOURCE phải chứa thư mục geobaseline/'
        shutil.copytree(CODE_SOURCE, CODE_DIR, dirs_exist_ok=True)
    else:
        with zipfile.ZipFile(CODE_SOURCE) as archive:
            for name in archive.namelist():
                target = (CODE_DIR / name).resolve()
                assert CODE_DIR.resolve() in target.parents or target == CODE_DIR.resolve(), 'ZIP có đường dẫn ngoài thư mục đích'
            archive.extractall(CODE_DIR)
sys.path.insert(0, str(CODE_DIR))
from geobaseline.bootstrap import stage_bundle
assert (CODE_DIR / 'geobaseline/train.py').is_file(), 'Không tìm thấy code sau khi chuẩn bị'

def run(arguments):
    arguments = [str(item) for item in arguments]
    print('Running:', ' '.join(arguments), flush=True)
    with subprocess.Popen(arguments, cwd=CODE_DIR, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        if process.wait() != 0:
            raise RuntimeError(f'Command failed: {arguments}')

run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements.txt'])
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 2, 'Bật GPU T4 x2'
print([torch.cuda.get_device_name(i) for i in range(2)])
"""),
    cell("code", """
# Cell 3: chuẩn bị split và xem ảnh trước/sau tiền xử lý.
if not (PREPARED / 'summary.json').exists():
    if PREPARED_SOURCE is not None:
        stage_bundle(PREPARED_SOURCE, PREPARED, 'summary.json')
    else:
        run([sys.executable, '-u', '-m', 'geobaseline.prepare', '--data-root', DATA_ROOT,
             '--output', PREPARED, '--workers', '4'])
print((PREPARED / 'summary.json').read_text())
run([sys.executable, '-m', 'geobaseline.preview', '--data-root', DATA_ROOT,
     '--prepared', PREPARED, '--output', WORK_DIR / 'preprocessing_preview.jpg', '--limit', '8'])
from IPython.display import Image, display
display(Image(filename=str(WORK_DIR / 'preprocessing_preview.jpg')))
"""),
    cell("markdown", """
## Huấn luyện

Xem ảnh mask phía trên trước khi tiếp tục. Mặc định 20 epoch, 2 epoch đầu chỉ train head,
FP16 và batch 32/GPU. Nếu OOM, đổi batch=16 và accumulation_steps=2 trong config mới trước khi bắt đầu.
Không dùng test để chọn mô hình hoặc điều chỉnh cấu hình.
"""),
    cell("code", """
# Cell 4: huấn luyện; checkpoint chọn bằng validation Macro-F1.
CONFIG = CODE_DIR / 'configs/t4x2.json'
print(CONFIG.read_text())
arguments = [sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
             '--nproc_per_node=2', '-m', 'geobaseline.train', '--data-root', DATA_ROOT,
             '--prepared', PREPARED, '--config', CONFIG, '--output', RUN]
if RESUME is not None:
    arguments += ['--resume', RESUME]
run(arguments)
"""),
    cell("code", """
# Cell 5: đánh giá best.pt trên test sau khi đã chọn cấu hình.
run([sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone',
     '--nproc_per_node=2', '-m', 'geobaseline.evaluation', '--data-root', DATA_ROOT,
     '--prepared', PREPARED, '--checkpoint', RUN / 'best.pt', '--split', 'test',
     '--output', WORK_DIR / 'test'])
metrics = json.loads((WORK_DIR / 'test/metrics.json').read_text())
for key in ['samples', 'evaluated_labels', 'num_output_labels', 'macro_f1_supported',
            'top1_accuracy', 'top3_accuracy', 'top5_accuracy', 'unsupported_labels']:
    print(key, ':', metrics[key])
"""),
    cell("code", """
# Cell 6: đóng gói checkpoint, manifest và kết quả để tải về.
export = Path('/kaggle/working/baseline124_results.zip')
with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in WORK_DIR.rglob('*'):
        if path.is_file():
            archive.write(path, path.relative_to(WORK_DIR))
from IPython.display import FileLink
os.chdir('/kaggle/working')
display(FileLink(export.name))
"""),
]
notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
             "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
notebook_path = ROOT / "notebooks/kaggle_t4x2.ipynb"
notebook_path.parent.mkdir(exist_ok=True)
notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
make_resume_notebook()

dist = ROOT / "dist"
dist.mkdir(exist_ok=True)
files = [ROOT / name for name in ["README.md", "HUONG_DAN_KAGGLE_T4X2.md", "HUONG_DAN_RESUME_30_EPOCH.md",
                                 "SAU_KHI_KAGGLE_HET_GIO.md", "pyproject.toml", "requirements.txt", ".gitignore"]]
for directory in ["geobaseline", "configs", "scripts", "tests", "notebooks"]:
    files.extend(p for p in (ROOT / directory).rglob("*") if p.is_file() and "__pycache__" not in p.parts)
for report in ["artifacts/verification.json", "artifacts/resume30_verification.json"]:
    if (ROOT / report).is_file():
        files.append(ROOT / report)
with zipfile.ZipFile(dist / "geoguessr_baseline.zip", "w", zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(files):
        archive.write(path, path.relative_to(ROOT))
prepared = ROOT / "artifacts/baseline124"
if prepared.is_dir():
    with zipfile.ZipFile(dist / "baseline124_splits.zip", "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(prepared.iterdir()):
            if path.is_file():
                archive.write(path, path.name)
print(f"Wrote {notebook_path} and ZIPs in {dist}")
