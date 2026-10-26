"""Rebuild a torch.save ZIP that a dataset host has already extracted."""
from pathlib import Path
import os
import zipfile


def rebuild_extracted_checkpoint(source, destination):
    source, destination = Path(source), Path(destination)
    if not ((source / 'data.pkl').is_file() and (source / 'version').is_file()
            and (source / 'data').is_dir()):
        raise ValueError(f'Not an extracted tensor checkpoint: {source}')
    if destination.resolve().is_relative_to(source.resolve()):
        raise ValueError('Rebuild destination must be outside the extracted checkpoint.')
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + '.rebuild.tmp')
    visited = set()
    try:
        with zipfile.ZipFile(temporary, 'w', zipfile.ZIP_STORED, allowZip64=True) as archive:
            for parent, directories, files in os.walk(source, followlinks=True):
                parent = Path(parent)
                resolved = parent.resolve(strict=True)
                if resolved in visited:
                    raise ValueError(f'Cycle or repeated directory inside extracted checkpoint: {parent}')
                visited.add(resolved)
                directories.sort()
                for name in sorted(files):
                    path = parent / name
                    # A single ZIP root is required by torch.load. Preserve all
                    # serialization records, including hidden .data metadata.
                    archive.write(path, 'archive/' + path.relative_to(source).as_posix())
        import torch
        state = torch.load(temporary, map_location='cpu', weights_only=True)
        required = {'model', 'optimizer', 'scheduler', 'scaler', 'epoch', 'config', 'labels',
                    'history', 'best_score', 'bad_epochs', 'manifest_sha256',
                    'preprocessing_version', 'world_size'}
        if not isinstance(state, dict) or not required.issubset(state):
            raise ValueError('Rebuilt archive is not a complete geobaseline training checkpoint.')
        del state
        temporary.replace(destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise
    return destination
