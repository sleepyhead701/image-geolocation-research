"""Stdlib Linux probe for Kaggle-style linked checkpoint input directories."""
import ast
import json
import os
from pathlib import Path
import re
import sys
import tempfile


def main():
    source = Path(__file__).resolve().parents[1] / 'scripts/kaggle_resume_cell.py'
    parsed = ast.parse(source.read_text(encoding='utf-8'))
    functions = ast.Module(body=[node for node in parsed.body if isinstance(node, ast.FunctionDef)
                                and node.name in {'checkpoint_role', 'directory_role', 'scan_checkpoint_inputs'}],
                           type_ignores=[])
    with tempfile.TemporaryDirectory(prefix='cs406-checkpoint-links-') as temporary:
        root = Path(temporary)
        incoming, mounts = root / 'input', root / 'mounts'
        incoming.mkdir()
        for role in ['last', 'best']:
            target = mounts / role
            target.mkdir(parents=True)
            (target / f'{role}.pt').write_bytes(b'only-a-discovery-probe')
            (incoming / f'{role}-pt').symlink_to(target, target_is_directory=True)
        (incoming / 'duplicate-last').symlink_to(mounts / 'last', target_is_directory=True)
        (mounts / 'last' / 'cycle').symlink_to(incoming, target_is_directory=True)
        assert list(incoming.rglob('last.pt')) == [], 'Old search should reproduce the missed mount.'
        scope = {'Path': Path, 'os': os, 're': re, 'sys': sys,
                 'CHECKPOINT_SEARCH_ROOTS': [incoming]}
        exec(compile(functions, str(source), 'exec'), scope)
        inventory = scope['scan_checkpoint_inputs']()
        assert inventory['errors'] == [], inventory['errors']
        for role in ['last.pt', 'best.pt']:
            matches = [item for item in inventory['checkpoints'] if item['role'] == role]
            assert len(matches) == 1, inventory
            assert Path(matches[0]['path']).is_file()
        # Generic file names still retain roles from separate last-pt/best-pt datasets.
        for role in ['last', 'best']:
            (mounts / role / f'{role}.pt').rename(mounts / role / 'model.pt')
        renamed = scope['scan_checkpoint_inputs']()
        for role in ['last.pt', 'best.pt']:
            assert sum(item['role'] == role for item in renamed['checkpoints']) == 1, renamed
        print(json.dumps({'old_rglob_misses_symlink_mounts': True,
                          'new_scan_finds_both': True, 'cycles_terminate': True,
                          'alias_candidates_deduplicated': True,
                          'dataset_role_hints_work': True, 'python': sys.version.split()[0]}))


if __name__ == '__main__':
    main()
