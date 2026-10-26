# Cell 1: tự tìm các Input đã gắn; không duyệt qua từng ảnh.
from pathlib import Path
import os

input_candidates = {'CODE_SOURCE': [], 'DATA_ROOT': [], 'PREPARED_SOURCE': []}
for parent, directories, files in os.walk('/kaggle/input'):
    parent = Path(parent)
    if {'Japan', 'Vietnam', 'United States'}.issubset(set(directories)):
        input_candidates['DATA_ROOT'].append(parent)
        directories[:] = []
    elif (parent / 'geobaseline/train.py').is_file():
        input_candidates['CODE_SOURCE'].append(parent)
        directories[:] = []
    elif {'manifest.csv', 'summary.json'}.issubset(set(files)):
        input_candidates['PREPARED_SOURCE'].append(parent)
        directories[:] = []
    else:
        for name, variable in [('geoguessr_baseline.zip', 'CODE_SOURCE'),
                               ('baseline124_splits.zip', 'PREPARED_SOURCE')]:
            if name in files:
                input_candidates[variable].append(parent / name)
for name, paths in input_candidates.items():
    print(name, '=', [str(path) for path in paths])


def choose_input(name, override=None, required=True):
    candidates = input_candidates[name]
    if override is not None:
        path = Path(override)
        if path.exists():
            return path
        if len(candidates) == 1:
            print(f'{name}: đường dẫn đã nhập không tồn tại: {path}. '
                  f'Dùng Input duy nhất tìm thấy: {candidates[0]}', flush=True)
            return candidates[0]
        raise FileNotFoundError(f'{name}: đường dẫn đã nhập không tồn tại: {path}. '
                                f'Các Input tìm thấy: {candidates}. '
                                'Sao chép đúng đường dẫn Cell 1 hoặc để None để tự tìm.')
    if len(candidates) == 1:
        return candidates[0]
    if not candidates and not required:
        return None
    raise RuntimeError(f'{name}: tìm thấy {len(candidates)} lựa chọn: {candidates}. '
                       f'Đặt {name} trong Cell 2; chỉ gắn một phiên bản mỗi loại Input.')
