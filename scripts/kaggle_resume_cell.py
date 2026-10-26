# Cell 3b: đặt SAU Cell 3 và TRƯỚC Cell 4 của notebook gốc.
# Code được nhúng trực tiếp vào kaggle_t4x2_resume.ipynb; không cần upload script này.
from pathlib import Path
import json, os, re, shutil, sys, torch
from geobaseline.io import load_prepared
from geobaseline.preprocessing import PREPROCESSING_VERSION
from geobaseline.checkpoint_archive import rebuild_extracted_checkpoint

CHECKPOINT_DIR = None  # Tự tìm. Nếu có nhiều kết quả: Path('/kaggle/input/TEN_DATASET/THU_MUC')
LAST_PT = None  # Nhận cả file hoặc thư mục dataset last-pt.
BEST_PT = None  # Nhận cả file hoặc thư mục dataset best-pt.
MAX_EPOCHS = 30
PATIENCE = 5
print('Resume loader: extracted-archive-v1', flush=True)
CHECKPOINT_SEARCH_ROOTS = [Path('/kaggle/input'), Path('/kaggle/working')]
for selected in [LAST_PT, BEST_PT, CHECKPOINT_DIR]:
    if selected is not None and Path(selected).is_dir():
        CHECKPOINT_SEARCH_ROOTS.insert(0, Path(selected))


def checkpoint_role(path):
    # Hỗ trợ cả tên có chữ hoa, .pth và hậu tố khi upload trùng tên.
    match = re.fullmatch(r'(best|last)(?:[ _-]?\(\d+\))?\.(?:pt|pth|ckpt)', path.name, re.IGNORECASE)
    return match.group(1).lower() + '.pt' if match else None


def directory_role(path):
    for part in reversed(path.parts):
        key = re.sub(r'[^a-z0-9]', '', part.lower())
        if key in {'last', 'lastpt', 'best', 'bestpt'}:
            return ('last' if key.startswith('last') else 'best') + '.pt'
    return None


def scan_checkpoint_inputs():
    inventory = {'python': sys.version.split()[0], 'roots': [], 'checkpoints': [], 'extracted_checkpoints': [],
                 'other_files_sample': [], 'errors': []}
    visited, files_seen = set(), set()
    data_root = globals().get('DATA_ROOT')
    data_root = Path(data_root).resolve() if data_root is not None else None

    def record_error(error):
        if len(inventory['errors']) < 20:
            inventory['errors'].append(str(error))

    for search_root in CHECKPOINT_SEARCH_ROOTS:
        search_root = Path(search_root)
        inventory['roots'].append({'path': str(search_root), 'exists': search_root.exists()})
        if not search_root.is_dir():
            continue
        # rglob không theo symlink thư mục mặc định; os.walk cần followlinks=True.
        for parent, directories, files in os.walk(search_root, followlinks=True, onerror=record_error):
            parent = Path(parent)
            try:
                resolved = parent.resolve(strict=True)
            except (OSError, RuntimeError) as error:
                record_error(error)
                directories[:] = []
                continue
            hint = directory_role(parent)
            directory_key = (resolved, hint)
            if directory_key in visited:
                directories[:] = []
                continue
            visited.add(directory_key)  # Tránh vòng lặp và giữ được gợi ý best-pt/last-pt của alias.
            if {'data.pkl', 'version'}.issubset(files) and (parent / 'data').is_dir():
                # torch.save dùng ZIP; một số nền tảng giải nén .pt thành các
                # record này. Giữ root để ghép lại sau khi đã chọn đúng nguồn.
                inventory['extracted_checkpoints'].append(
                    {'path': str(parent), 'resolved': str(resolved), 'role': hint})
                directories[:] = []
            if resolved == data_root:
                directories[:] = []  # Không quét 50.000 ảnh; vẫn xét file ở gốc dataset.
            else:
                directories[:] = sorted(name for name in directories if name not in
                                        {'.git', '__pycache__', '.pytest_cache', '.venv', '_checkpoint_rebuilt'})
            for name in sorted(files):
                path = parent / name
                try:
                    if not path.is_file():
                        continue
                    real_file = path.resolve(strict=True)
                    is_checkpoint = path.suffix.lower() in {'.pt', '.pth', '.ckpt'}
                    role = checkpoint_role(path) or (hint if is_checkpoint else None)
                    file_key = (real_file, role)
                    if file_key in files_seen:
                        continue
                    files_seen.add(file_key)
                    if role is not None or is_checkpoint:
                        inventory['checkpoints'].append({'path': str(path), 'resolved': str(real_file),
                                                         'bytes': path.stat().st_size, 'role': role})
                    elif len(inventory['other_files_sample']) < 80:
                        inventory['other_files_sample'].append(str(path))
                except (OSError, RuntimeError) as error:
                    record_error(error)
    return inventory


checkpoint_inventory = scan_checkpoint_inputs()
inventory_path = RUN.parent / 'checkpoint_inventory.json'
inventory_path.parent.mkdir(parents=True, exist_ok=True)
inventory_path.write_text(json.dumps(checkpoint_inventory, ensure_ascii=False, indent=2), encoding='utf-8')
print('Checkpoint tìm thấy:', json.dumps(checkpoint_inventory['checkpoints'], ensure_ascii=False), flush=True)
print('Checkpoint đã giải nén:', json.dumps(checkpoint_inventory['extracted_checkpoints'], ensure_ascii=False), flush=True)
print('Chi tiết dò file:', inventory_path, flush=True)


def restore_extracted(filename, directory=None):
    candidates = [item for item in checkpoint_inventory['extracted_checkpoints']
                  if (item['role'] in {filename, None} if directory is not None else item['role'] == filename)]
    if directory is not None:
        root = Path(directory).resolve()
        candidates = [item for item in candidates if Path(item['path']).resolve().is_relative_to(root)]
    # Two symlink aliases to the same serialization tree count as one source.
    candidates = {item['resolved']: item for item in candidates}
    if len(candidates) > 1:
        raise RuntimeError(f'Nhiều checkpoint đã giải nén cho {filename}: {list(candidates)}. '
                           'Đặt LAST_PT/BEST_PT là thư mục chứa đúng một data.pkl.')
    if not candidates:
        return None
    source = Path(next(iter(candidates.values()))['path'])
    print(f'Phát hiện checkpoint đã giải nén: {source}. Đang ghép lại {filename}...', flush=True)
    result = rebuild_extracted_checkpoint(source, RUN.parent / '_checkpoint_rebuilt' / filename)
    print('Đã ghép và kiểm tra torch.load thành công:', result, flush=True)
    return result


def find_checkpoint(filename, explicit=None, directory=None, preferred_directory=None):
    if explicit is not None:
        path = Path(explicit)
        if path.is_dir():
            return find_checkpoint(filename, directory=path)
        if not path.is_file():
            raise FileNotFoundError(f'Không tìm thấy file checkpoint: {path}')
        return path
    if directory is not None:
        path = Path(directory) / filename
        if not path.is_file():
            directory_root = Path(directory).resolve()
            matches = [Path(item['path']) for item in checkpoint_inventory['checkpoints']
                       if item['role'] == filename and Path(item['path']).resolve().is_relative_to(directory_root)]
            if not matches:
                matches = [Path(item['path']) for item in checkpoint_inventory['checkpoints']
                           if item['role'] is None and Path(item['path']).resolve().is_relative_to(directory_root)]
            if len(matches) == 1:
                return matches[0]
            if not matches:
                restored = restore_extracted(filename, directory)
                if restored is not None:
                    return restored
            print(json.dumps(checkpoint_inventory, ensure_ascii=False, indent=2), flush=True)
            raise FileNotFoundError(f'Thiếu {path}; có thể đặt LAST_PT và BEST_PT riêng nếu khác thư mục. '
                                    f'Xem {inventory_path}.')
        return path
    if preferred_directory is not None:
        sibling = Path(preferred_directory) / filename
        if sibling.is_file():
            return sibling
    matches = sorted(Path(item['path']) for item in checkpoint_inventory['checkpoints'] if item['role'] == filename)
    if preferred_directory is not None:
        siblings = [path for path in matches if path.parent.resolve() == Path(preferred_directory).resolve()]
        if len(siblings) == 1:
            return siblings[0]
    if len(matches) != 1:
        setting = 'LAST_PT' if filename == 'last.pt' else 'BEST_PT'
        if not matches:
            restored = restore_extracted(filename)
            if restored is not None:
                return restored
            print(json.dumps(checkpoint_inventory, ensure_ascii=False, indent=2), flush=True)
            raise RuntimeError(f'Tìm thấy 0 file {filename} trong filesystem phiên này. '
                               f'Xem {inventory_path}; mở rộng Input và Copy file path vào {setting}. '
                               'Nếu Save & Run All không nhận file upload của Draft, tạo một Kaggle Dataset '
                               'chứa hai checkpoint rồi Add Input dataset đó vào notebook.')
        raise RuntimeError(f'Tìm thấy {len(matches)} file {filename}: {matches}. '
                           f'Đặt {setting} là đường dẫn file, hoặc CHECKPOINT_DIR nếu cùng thư mục.')
    return matches[0]


if (RUN / 'last.pt').is_file():
    last_path = RUN / 'last.pt'  # Giữ checkpoint working mới nhất khi chạy lại cell.
    best_path = RUN / 'best.pt' if (RUN / 'best.pt').is_file() else find_checkpoint(
        'best.pt', BEST_PT, CHECKPOINT_DIR, RUN)
else:
    last_path = find_checkpoint('last.pt', LAST_PT, CHECKPOINT_DIR)
    best_path = find_checkpoint('best.pt', BEST_PT, CHECKPOINT_DIR, last_path.parent)
print('Nguồn last.pt:', last_path)
print('Nguồn best.pt:', best_path)

last = torch.load(last_path, map_location='cpu', weights_only=True)
best = torch.load(best_path, map_location='cpu', weights_only=True)
labels, _, _, summary = load_prepared(PREPARED)
if last['manifest_sha256'] != summary['manifest_sha256'] or last['labels'] != labels:
    raise ValueError('Split/nhãn khác checkpoint. Dùng PREPARED_SOURCE của lần train cũ.')
if last['preprocessing_version'] != PREPROCESSING_VERSION or last['world_size'] != 2:
    raise ValueError('Cần code/preprocessing cũ và world_size=2 cho notebook này.')
if last.get('smoke_run', False):
    raise ValueError('Đây là checkpoint smoke, không phải run huấn luyện đầy đủ.')
for key in ['labels', 'manifest_sha256', 'preprocessing_version', 'world_size']:
    if best[key] != last[key]:
        raise ValueError(f'best.pt và last.pt không khớp trường {key}.')
# best có thể thuộc giai đoạn 20 epoch trước khi last được kéo dài lên 30.
identity = lambda config: {key: value for key, value in config.items() if key not in {'epochs', 'patience'}}
if identity(best['config']) != identity(last['config']) or best['config']['epochs'] > last['config']['epochs']:
    raise ValueError('best.pt và last.pt khác cấu hình huấn luyện ngoài giới hạn epoch/patience.')
if best['epoch'] > last['epoch'] or best['history'] != last['history'][:len(best['history'])]:
    raise ValueError('best.pt và last.pt không cùng lịch sử run; kiểm tra dataset checkpoint.')
if last['config']['epochs'] > MAX_EPOCHS:
    raise ValueError('Checkpoint đã có giới hạn lớn hơn 30; không tự rút ngắn lịch huấn luyện.')
if last['epoch'] + 1 > MAX_EPOCHS:
    raise ValueError('Checkpoint đã vượt quá số epoch tối đa yêu cầu.')

# Nếu bị ngắt giữa hai lần ghi last rồi best, last có thể chứa model tốt nhất mới.
best_source = best_path
if best['best_score'] != last['best_score']:
    if last['history'][-1]['val_macro_f1_supported'] != last['best_score']:
        raise ValueError('Thiếu best.pt tương ứng với best_score trong last.pt.')
    best_source = last_path
    print('Khôi phục best.pt từ last.pt vì epoch cuối là best mới nhất.')

RUN.mkdir(parents=True, exist_ok=True)
for src, dst in [(last_path, RUN / 'last.pt'), (best_source, RUN / 'best.pt')]:
    if src.resolve() != dst.resolve():
        shutil.copy2(src, dst)
CONFIG = CODE_DIR / 'configs/t4x2.json'
CONFIG.write_text(json.dumps(last['config'], indent=2), encoding='utf-8')
RESUME = RUN / 'last.pt'
RESUME_OPTIONS = ['--extend-epochs', str(MAX_EPOCHS), '--resume-patience', str(PATIENCE)]
print('RESUME =', RESUME)
print('Đã hoàn thành epoch:', last['epoch'] + 1)
print('Giới hạn epoch:', last['config']['epochs'], '→', MAX_EPOCHS)
print('Patience:', PATIENCE, '| Bộ đếm không cải thiện được giữ lại:', last['bad_epochs'])
if last['epoch'] + 1 < MAX_EPOCHS and last['bad_epochs'] < PATIENCE:
    print('Epoch tiếp theo:', last['epoch'] + 2, '/', MAX_EPOCHS)
print('Best validation Macro-F1 đã ghi nhận:', last['best_score'])
print('Cosine giảm từ LR trong optimizer checkpoint; không khởi động lại mỗi lần resume.')
print('Nếu LR đã bằng 0: dùng 1% LR gốc. Nếu đã đủ epoch/patience: chuyển sang đánh giá.')
del last, best
