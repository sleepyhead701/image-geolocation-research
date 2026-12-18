"""Build a standalone Kaggle notebook; only the image dataset is required."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def cell(kind, source):
    result = {'cell_type': kind, 'id': hashlib.sha256((kind + source).encode()).hexdigest()[:12],
              'metadata': {}, 'source': source.strip().splitlines(keepends=True)}
    if kind == 'code':
        result.update(execution_count=None, outputs=[])
    return result


def main():
    names = ['geobaseline/__init__.py', 'geobaseline/io.py', 'geobaseline/bootstrap.py',
             'geobaseline/preprocessing.py', 'geobaseline/vlm_protocol.py', 'geobaseline/vlm_benchmark.py',
             'requirements-vlm.txt', 'configs/qwen_paper_all.json']
    sources = {name: (ROOT / name).read_text(encoding='utf-8') for name in names}
    cells = [cell('markdown', '''
# Qwen3-VL-4B: đánh giá quốc gia theo protocol EarthVision 2026

1. Gắn Input chứa `compressed_dataset`, bật **T4 × 2** và Internet.
2. Mặc định `paper_all_raw`: toàn bộ 49.997 ảnh/124 nhãn, giữ UI, không fine-tune.
3. Chọn Save Version → Save & Run All. Notebook có sẵn source; không cần code dataset hoặc best.pt/last.pt.
4. Mỗi GPU chạy một bản Qwen FP16, không quantize. Lưu dự đoán sau từng ảnh; worker chạy tối đa 9 giờ và được rút ngắn để dừng khoảng giờ thứ 11 tính từ Cell 1, chừa thời gian xuất kết quả.
5. Nếu chưa đủ ảnh, thêm Output/ZIP kết quả vào Input và chạy lại để tiếp tục. Báo cáo thiếu ảnh luôn được đánh dấu partial.

Paper chưa công bố script đánh giá, prompt nguyên văn, revision và đầy đủ hyperparameter. Đây là triển khai protocol đã mô tả, **không khẳng định tái lập chính xác 74,79%**. Prompt, model revision và các lựa chọn bổ sung đều được lưu trong `vlm_run.json`.

Để so với EfficientNet trên cùng ảnh test đã mask, chọn `PROFILE = 'baseline_test_masked'` và gắn split cũ. Không đánh giá EfficientNet đã train trên toàn bộ 49.997 ảnh rồi so với zero-shot.
''')]
    setup = '''
# Cell 1: cấu hình và cài source/dependency vào working.
from pathlib import Path
import json, os, shutil, subprocess, sys, time, zipfile
SESSION_STARTED = time.monotonic()  # Bắt đầu trước pip, kiểm tra ảnh và tải model.
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'

PROFILE = 'paper_all_raw'  # Hoặc 'baseline_test_masked' để so với baseline 7.502 ảnh test.
PROMPT_MODE = 'unconstrained'  # Bảng 3 paper; 'constrained' tương ứng cung cấp 124 nhãn ứng viên.
DATA_ROOT = None  # Tự tìm compressed_dataset.
PREPARED_SOURCE = None  # Tự tìm split nếu PROFILE='baseline_test_masked'.
RESUME_SOURCE = None  # Thư mục có vlm_run.json hoặc ZIP kết quả; tự tìm nếu duy nhất.
REQUIRE_RESUME = False  # Bản safe_resume đặt True để từ chối chạy lại từ đầu.
SAMPLE_LIMIT = None  # Có thể đặt 10 cho smoke; phải dùng run khác khi trở lại toàn bộ dữ liệu.
BATCH_SIZE = 1  # Mỗi T4 một model FP16. Không tự giảm độ phân giải/quantize nếu OOM.
MAX_NEW_TOKENS = 128
MAX_PIXELS = None  # None: processor gốc. Override sẽ được ghi là thay đổi protocol.
TIME_BUDGET_SECONDS = 9 * 60 * 60  # Giới hạn riêng cho worker.
SESSION_BUDGET_SECONDS = 11 * 60 * 60  # Tính cả chuẩn bị; chừa khoảng 1 giờ trước hard limit 12 giờ.
BASELINE_GEOMETRY = {'width': 512, 'height': 256, 'mask_ui': True}  # Theo run EfficientNet trong log của bạn.
CODE_DIR = Path('/kaggle/working/geoguessr_vlm')
WORK_DIR = Path('/kaggle/working/qwen_country_eval')
RUN = WORK_DIR / f'{PROFILE}_{PROMPT_MODE}'
if SAMPLE_LIMIT is not None:
    RUN = RUN.with_name(RUN.name + f'_smoke{SAMPLE_LIMIT}')
CODE_DIR.mkdir(parents=True, exist_ok=True)
WORK_DIR.mkdir(parents=True, exist_ok=True)
'''
    setup += f'BUNDLED_SOURCES = {sources!r}\n'
    setup += '''
for name, source in BUNDLED_SOURCES.items():
    path = CODE_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding='utf-8')
sys.path.insert(0, str(CODE_DIR))

def remaining_worker_seconds():
    elapsed = max(0.0, time.monotonic() - SESSION_STARTED)
    return max(0, min(int(TIME_BUDGET_SECONDS), int(SESSION_BUDGET_SECONDS - elapsed)))

def run(arguments, check=True):
    arguments = [str(item) for item in arguments]
    print('Running:', ' '.join(arguments), flush=True)
    with subprocess.Popen(arguments, cwd=CODE_DIR, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
        for line in process.stdout:
            print(line, end='', flush=True)
        code = process.wait()
    if check and code:
        raise RuntimeError(f'Command failed ({code}): {arguments}')
    return code

run([sys.executable, '-m', 'pip', 'install', '-r', 'requirements-vlm.txt', '--disable-pip-version-check'])
import torch
assert torch.cuda.is_available() and torch.cuda.device_count() == 2, 'Chọn GPU T4 x2'
print('GPUs:', [torch.cuda.get_device_name(i) for i in range(2)])
'''
    cells.append(cell('code', setup))
    cells.append(cell('code', '''
# Cell 2: tìm ảnh/split/progress; kiểm tra fingerprint trước khi tải model.
from geobaseline.bootstrap import stage_bundle

request = json.loads((CODE_DIR / 'configs/qwen_paper_all.json').read_text())
request.update(profile=PROFILE, prompt_mode=PROMPT_MODE, batch_size=BATCH_SIZE,
               max_new_tokens=MAX_NEW_TOKENS, processor_max_pixels=MAX_PIXELS, sample_limit=SAMPLE_LIMIT)
candidates = {'images': [], 'prepared': [], 'resume': []}
visited = set()
for parent, directories, files in os.walk('/kaggle/input', followlinks=True):
    parent = Path(parent)
    resolved = parent.resolve()
    if resolved in visited:
        directories[:] = []
        continue
    visited.add(resolved)
    if {'Japan', 'Vietnam', 'United States'}.issubset(directories):
        candidates['images'].append(parent)
        directories[:] = []
    elif 'vlm_run.json' in files:
        meta = json.loads((parent / 'vlm_run.json').read_text())
        if meta['config'] == request:
            candidates['resume'].append(parent)
        directories[:] = []
    elif {'manifest.csv', 'labels.json', 'summary.json'}.issubset(files):
        candidates['prepared'].append(parent)
        directories[:] = []
    elif {'data.pkl', 'version'}.issubset(files):
        directories[:] = []  # Không cần checkpoint EfficientNet.
    elif 'baseline124_splits.zip' in files:
        candidates['prepared'].append(parent / 'baseline124_splits.zip')
for name, paths in candidates.items():
    print(name, ':', [str(path) for path in paths])

def pick(name, selected, required=True):
    if selected is not None:
        path = Path(selected)
        if not path.exists():
            raise FileNotFoundError(path)
        return path
    paths = candidates[name]
    if len(paths) == 1:
        return paths[0]
    if not paths and not required:
        return None
    raise RuntimeError(f'{name}: {len(paths)} lựa chọn; đặt đường dẫn thủ công ở Cell 1: {paths}')

DATA_ROOT = pick('images', DATA_ROOT)
if not (RUN / 'vlm_run.json').exists():
    source = pick('resume', RESUME_SOURCE, required=False)
    if source is not None:
        stage_bundle(source, RUN, 'vlm_run.json')
        print('Đã khôi phục progress từ', source)
if REQUIRE_RESUME and not (RUN / 'vlm_run.json').is_file():
    raise RuntimeError('Chưa tìm thấy progress cũ. Gắn Output phiên trước hoặc đặt RESUME_SOURCE đúng; chưa tải model/chạy lại từ đầu.')
PREPARED = None
if PROFILE == 'baseline_test_masked':
    source = pick('prepared', PREPARED_SOURCE)
    PREPARED = WORK_DIR / 'prepared'
    stage_bundle(source, PREPARED, 'summary.json')
CONFIG = WORK_DIR / 'request.json'
CONFIG.write_text(json.dumps(request, indent=2), encoding='utf-8')
BASELINE_CONFIG = WORK_DIR / 'baseline_geometry.json'
BASELINE_CONFIG.write_text(json.dumps(BASELINE_GEOMETRY), encoding='utf-8')
arguments = [sys.executable, '-u', '-m', 'geobaseline.vlm_benchmark', 'prepare',
             '--data-root', DATA_ROOT, '--config', CONFIG, '--output', RUN]
if PREPARED is not None:
    arguments += ['--prepared', PREPARED, '--baseline-config', BASELINE_CONFIG]
run(arguments)
'''))
    cells.append(cell('code', '''
# Cell 3: tải snapshot model đã pin một lần, trước khi tạo hai worker.
from huggingface_hub import snapshot_download
from geobaseline.vlm_benchmark import completed_rows, load_run

spec, records = load_run(RUN)
already_done = completed_rows(RUN, spec, records)
print('Đã có dự đoán:', len(already_done), '/', len(records))
if REQUIRE_RESUME and not already_done:
    raise RuntimeError('Progress chưa có prediction hợp lệ. Kiểm tra hai file predictions.rank*.jsonl; chưa tải model/chạy lại từ đầu.')
MODEL_PATH = None
if len(already_done) < len(records) and remaining_worker_seconds() >= 60:
    MODEL_PATH = snapshot_download(
        repo_id=request['model_id'], revision=request['model_revision'],
        cache_dir='/kaggle/temp/qwen_hf_cache',
        allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', '*.tiktoken', '*.jinja'])
    print('Model snapshot:', MODEL_PATH)
elif len(already_done) < len(records):
    print('Hết ngân sách toàn phiên sau bước chuẩn bị; bỏ qua suy luận và xuất progress.')
'''))
    cells.append(cell('code', '''
# Cell 4: hai model replica độc lập; không dùng DDP training hoặc NCCL collectives.
worker_status = 0
worker_budget = remaining_worker_seconds()  # Trừ cả thời gian tải model vừa thực hiện.
print('Ngân sách worker sau chuẩn bị:', worker_budget, 'giây')
if MODEL_PATH is not None and worker_budget >= 60:
    worker_status = run([
        sys.executable, '-u', '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
        '-m', 'geobaseline.vlm_benchmark', 'worker', '--data-root', DATA_ROOT, '--output', RUN,
        '--model-path', MODEL_PATH, '--time-budget-seconds', worker_budget], check=False)
elif MODEL_PATH is not None:
    print('Hết ngân sách toàn phiên; bỏ qua worker để xuất progress.')
'''))
    cells.append(cell('code', '''
# Cell 5: báo cáo cả khi tạm dừng do time budget; partial không được coi là điểm toàn tập.
run([sys.executable, '-u', '-m', 'geobaseline.vlm_benchmark', 'report', '--output', RUN])
metrics = json.loads((RUN / 'metrics.json').read_text())
for key in ['samples', 'expected_samples', 'complete', 'top1_accuracy', 'top5_accuracy',
            'macro_f1_supported', 'invalid_schema_samples', 'image_error_samples', 'exact_reproduction']:
    print(key, ':', metrics[key])
if not metrics['complete']:
    print('CHƯA ĐỦ ẢNH: lưu ZIP dưới đây, gắn lại làm Input để tiếp tục; chưa so số này với paper.')
'''))
    cells.append(cell('code', '''
# Cell 6: xuất đủ progress/raw predictions/config để tải về hoặc chạy tiếp.
export = Path('/kaggle/working/qwen_paper_results.zip')
with zipfile.ZipFile(export, 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(RUN.rglob('*')):
        if path.is_file() and not path.name.endswith('.tmp'):
            archive.write(path, path.relative_to(RUN))
from IPython.display import FileLink, display
os.chdir('/kaggle/working')
display(FileLink(export.name))
print('Kết quả/progress:', RUN)
if worker_status:
    raise RuntimeError('Worker gặp lỗi. ZIP progress đã lưu; xem traceback phía trên rồi resume cùng config.')
'''))
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python 3', 'language': 'python',
                 'name': 'python3'}, 'language_info': {'name': 'python'}}, 'nbformat': 4, 'nbformat_minor': 5}
    path = ROOT / 'notebooks/kaggle_qwen3vl_paper_eval.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    safe_path = ROOT / 'notebooks/kaggle_qwen3vl_paper_eval_safe_resume.ipynb'
    safe_notebook = json.loads(json.dumps(notebook))
    for item in safe_notebook['cells']:
        if item['cell_type'] == 'code':
            source = ''.join(item['source']).replace('REQUIRE_RESUME = False', 'REQUIRE_RESUME = True')
            item['source'] = source.splitlines(keepends=True)
    safe_notebook['cells'][0]['source'] += ['\n\n**Bản RESUME:** bắt buộc gắn progress có prediction hợp lệ của phiên trước. Nếu thiếu, notebook báo lỗi trước khi tải model, tránh chạy lại từ đầu.\n']
    safe_path.write_text(json.dumps(safe_notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    bundle_names = names + ['scripts/make_qwen_paper_notebook.py',
                            'notebooks/kaggle_qwen3vl_paper_eval.ipynb',
                            'notebooks/kaggle_qwen3vl_paper_eval_safe_resume.ipynb', 'HUONG_DAN_QWEN_PAPER_EVAL.md',
                            'tests/test_vlm_protocol.py', 'tests/test_vlm_benchmark.py',
                            'tests/test_vlm_worker.py', 'tests/probe_qwen_inference.py',
                            'tests/test_qwen_notebook_budget.py',
                            'artifacts/qwen_paper_eval_verification.json',
                            'artifacts/qwen_notebook_time_fix_verification.json']
    with zipfile.ZipFile(ROOT / 'dist/geoguessr_qwen_paper_eval.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
        for name in bundle_names:
            if (ROOT / name).is_file():
                archive.write(ROOT / name, name)
    print(path)


if __name__ == '__main__':
    main()
