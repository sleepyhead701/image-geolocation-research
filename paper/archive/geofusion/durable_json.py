"""Persist JSON only after the complete temporary file reaches the filesystem."""
import json
import os
from pathlib import Path


def atomic_json(path, value):
    path = Path(path)
    payload = (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')
    temporary = path.with_name(path.name + '.tmp')
    try:
        with temporary.open('wb') as stream:
            written = stream.write(payload)
            if written != len(payload):
                raise OSError('Incomplete metadata write')
            stream.flush()
            os.fsync(stream.fileno())
        if temporary.read_bytes() != payload:
            raise OSError('Metadata read-back differs from the committed bytes')
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
