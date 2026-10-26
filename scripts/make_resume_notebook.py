"""Generate a self-contained 30-epoch resume notebook, including trainer updates."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def code_cell(source):
    return {'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [],
            'id': hashlib.sha256(source.encode()).hexdigest()[:12],
            'source': source.splitlines(keepends=True)}


def main():
    notebook = json.loads((ROOT / 'notebooks/kaggle_t4x2.ipynb').read_text(encoding='utf-8'))
    cells = deepcopy(notebook['cells'])
    cells[0]['source'] = [
        '# CS406: tiếp tục EfficientNet-B0 đến tối đa 30 epoch trên Kaggle T4 x2\n',
        '\n',
        'Gắn lại các Input code, ảnh, split cũ và **best.pt + last.pt** (cùng thư mục hoặc hai Input riêng đều được).\n',
        'Notebook tự tìm đường dẫn nếu mỗi loại Input chỉ có một lựa chọn.\n',
        'Nếu có nhiều lựa chọn, đặt đường dẫn trong Cell 2 / LAST_PT, BEST_PT hoặc CHECKPOINT_DIR trong Cell 3b.\n',
        'LAST_PT và BEST_PT nhận cả đường dẫn file lẫn thư mục dataset riêng.\n',
        'Cell 3b theo liên kết thư mục và lưu checkpoint_inventory.json trước khi khôi phục.\n',
        'Nếu .pt đã bị giải nén thành data.pkl/data/version, tự ghép lại rồi kiểm tra torch.load.\n',
        'Không cần upload lại code ZIP: Cell 2b đã nhúng bản cập nhật trainer.\n',
        'Tiếp tục từ last.pt; tối đa **30 epoch tổng cộng**, early stopping **5 epoch**.\n',
        'Giữ optimizer/AMP/lịch sử/best/bộ đếm dừng sớm; cosine giảm từ LR hiện tại.\n',
        'Nếu LR bằng 0 thì dùng 1% LR ban đầu; lịch chỉ đặt lại khi tăng giới hạn lần đầu.\n',
        'Bật GPU T4 x2 và Internet, sau đó **Save Version → Save & Run All**.\n',
        'Checkpoint Input chỉ được đọc; bản tiếp tục nằm trong working.\n',
        'Cell 5 đánh giá test sau khi kết thúc; không dùng test để quyết định train thêm.\n',
    ]
    for index, item in enumerate(cells):
        source = ''.join(item['source'])
        if item['cell_type'] == 'code' and source.startswith('# Cell 1:'):
            cells[index] = code_cell((ROOT / 'scripts/kaggle_find_inputs.py').read_text(encoding='utf-8'))
        elif item['cell_type'] == 'code' and source.startswith('# Cell 2:'):
            source = source.replace('# Cell 2: sửa ba đường dẫn từ kết quả Cell 1, rồi chạy cài đặt/kiểm tra GPU.',
                                    '# Cell 2: để None để tự tìm; nếu trùng Input, điền đường dẫn cụ thể.')
            source = source.replace("CODE_SOURCE = Path('/kaggle/input/YOUR_CODE')", 'CODE_SOURCE = None')
            source = source.replace("DATA_ROOT = Path('/kaggle/input/YOUR_DATASET/compressed_dataset')", 'DATA_ROOT = None')
            source = source.replace('assert CODE_SOURCE.exists()',
                                    "CODE_SOURCE = choose_input('CODE_SOURCE', CODE_SOURCE)\n"
                                    "DATA_ROOT = choose_input('DATA_ROOT', DATA_ROOT)\n"
                                    "PREPARED_SOURCE = choose_input('PREPARED_SOURCE', PREPARED_SOURCE, required=False)\n\n"
                                    'assert CODE_SOURCE.exists()')
            cells[index] = code_cell(source)
        elif item['cell_type'] == 'code' and source.startswith('# Cell 4:'):
            source = source.replace("arguments += ['--resume', RESUME]",
                                    "arguments += ['--resume', RESUME] + RESUME_OPTIONS")
            cells[index] = code_cell(source)
        elif item['cell_type'] == 'code' and source.startswith('# Cell 5:'):
            source = source.replace("run([sys.executable", "TEST_OUTPUT = WORK_DIR / 'test'\n"
                                    "suffix = 2\n"
                                    "while TEST_OUTPUT.exists() and any(TEST_OUTPUT.iterdir()):\n"
                                    "    TEST_OUTPUT = WORK_DIR / f'test_{suffix}'\n"
                                    "    suffix += 1\n"
                                    "print('Test output:', TEST_OUTPUT)\n"
                                    "run([sys.executable", 1)
            source = source.replace("'--output', WORK_DIR / 'test'", "'--output', TEST_OUTPUT")
            source = source.replace("WORK_DIR / 'test/metrics.json'", "TEST_OUTPUT / 'metrics.json'")
            cells[index] = code_cell(source)
        if item['cell_type'] == 'markdown' and '## Huấn luyện' in ''.join(item['source']):
            item['source'] = [
                '## Tiếp tục huấn luyện\n',
                '\n',
                'Cell 3b phục hồi cả last.pt và best.pt; Cell 4 yêu cầu tối đa 30 epoch, patience=5.\n',
                'Chỉ tăng giới hạn epoch và giữ/cập nhật patience; các thiết lập còn lại lấy từ checkpoint.\n',
                'Cosine mới bắt đầu ở LR cho epoch kế tiếp trong optimizer, giảm về 0 sau epoch 30.\n',
                'Nếu checkpoint đã có giới hạn 30, khôi phục nguyên scheduler, không đặt lại lịch.\n',
                'Bộ đếm dừng sớm không reset; nếu đã có 5 epoch không cải thiện thì không train thêm.\n',
                'Không dùng test để chọn mô hình hoặc điều chỉnh cấu hình.\n',
            ]
    # These sources are written only to the working copy. Old uploaded code ZIPs
    # remain usable; the subprocesses run the bundled, reviewed trainer below.
    updates = {name: (ROOT / name).read_text(encoding='utf-8')
               for name in ['geobaseline/resume.py', 'geobaseline/train.py', 'geobaseline/checkpoint_archive.py']}
    update_source = (
        '# Cell 2b: cập nhật trainer trong working; không cần thay code ZIP ở Input.\n'
        'import importlib\n'
        f'TRAINER_UPDATES = {updates!r}\n'
        'for relative, contents in TRAINER_UPDATES.items():\n'
        '    (CODE_DIR / relative).write_text(contents, encoding="utf-8")\n'
        'importlib.invalidate_caches()\n'
        'print("Trainer hỗ trợ kéo dài epoch đã sẵn sàng trong", CODE_DIR)\n'
    )
    index = next(i for i, cell in enumerate(cells)
                 if cell['cell_type'] == 'code' and ''.join(cell['source']).startswith('# Cell 3:'))
    cells.insert(index, code_cell(update_source))
    text = (ROOT / 'scripts/kaggle_resume_cell.py').read_text(encoding='utf-8')
    index = next(i for i, cell in enumerate(cells)
                 if cell['cell_type'] == 'code' and ''.join(cell['source']).startswith('# Cell 4:'))
    cells.insert(index, code_cell(text))
    notebook['cells'] = cells
    path = ROOT / 'notebooks/kaggle_t4x2_resume.ipynb'
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding='utf-8')
    print(path)
    # The user supplied these two dataset directories while debugging Kaggle.
    preset = deepcopy(notebook)
    for cell in preset['cells']:
        source = ''.join(cell['source'])
        if cell['cell_type'] == 'code' and source.startswith('# Cell 3b:'):
            source = source.replace('LAST_PT = None',
                                    "LAST_PT = Path('/kaggle/input/datasets/phcthin701/last-pt')", 1)
            source = source.replace('BEST_PT = None',
                                    "BEST_PT = Path('/kaggle/input/datasets/phcthin701/best-pt')", 1)
            cell.update(code_cell(source))
    preset['cells'][0]['source'].append(
        '\nBản này điền sẵn LAST_PT/BEST_PT theo hai thư mục dataset của phcthin701.\n')
    preset_path = ROOT / 'notebooks/kaggle_t4x2_resume_phcthin701.ipynb'
    preset_path.write_text(json.dumps(preset, ensure_ascii=False, indent=2), encoding='utf-8')
    print(preset_path)
    archive_fix_path = ROOT / 'notebooks/kaggle_t4x2_resume_archive_fix.ipynb'
    archive_fix_path.write_text(json.dumps(preset, ensure_ascii=False, indent=2), encoding='utf-8')
    print(archive_fix_path)


if __name__ == '__main__':
    main()
