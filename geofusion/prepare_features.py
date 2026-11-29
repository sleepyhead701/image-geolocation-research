"""Verify the fixed split and cache official frozen rectangular embeddings."""
import argparse
from functools import partial
import json
from pathlib import Path
from filelock import FileLock
import torch
from geobaseline.io import file_sha256
from .foundation_backbones import download_model
from .foundation_cache import cache_features
from .rectangular import encode_resolution
from .train import verify_split


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path.cwd())
    p.add_argument('--prepared', type=Path, default=Path(__file__).resolve().parents[1]/'metadata/split')
    p.add_argument('--data-root', type=Path)
    p.add_argument('--models-root', type=Path)
    p.add_argument('--output', type=Path)
    p.add_argument('--device', default='auto')
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--validate-only', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    a.prepared = a.prepared.resolve()
    labels, rows, support, summary = verify_split(a.prepared)
    if a.validate_only:
        print(json.dumps({'labels':len(labels),'images':len(rows),
            'split_counts':summary['split_counts'],'manifest_sha256':summary['manifest_sha256'],
            'test_supported_labels':sum(int(s['test'])>0 for s in support)}))
        return
    data = (a.data_root or root/'data/compressed_dataset').resolve()
    models = (a.models_root or root/'models').resolve()
    output = (a.output or root/'cache/streetclip672').resolve()
    if any(not path.is_relative_to(root) for path in (a.prepared,data,models,output)):
        raise ValueError('Keep data, model/cache output and prepared split inside --root')
    if a.batch_size<=0 or a.workers<0:
        raise ValueError('Invalid loader parameters')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
    torch.set_num_threads(2)
    output.parent.mkdir(parents=True,exist_ok=True)
    with FileLock(str(output)+'.lock',timeout=0):
        model_dir = download_model('streetclip',models)
        result = cache_features('streetclip',model_dir,data,rows,summary,output,device,
            batch_size=a.batch_size,workers=a.workers,
            view_encoder=partial(encode_resolution,size=(672,294)),
            view_spec={'canvas_width_height':[672,294],'mode':'aspect_preserving_rectangular',
                       'source_sha256':file_sha256(Path(__file__).with_name('rectangular.py'))})
    print(json.dumps(result))


if __name__=='__main__':
    main()
