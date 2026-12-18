"""Verify the user-supplied best checkpoint and copy its original bytes."""
from pathlib import Path
import argparse
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geobaseline.io import load_prepared, file_sha256
from geofusion.residual import load_country_baseline
from geofusion.residual_cache import atomic_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',required=True)
    parser.add_argument('--prepared',default=str(ROOT/'artifacts/baseline124'))
    parser.add_argument('--output',required=True)
    args = parser.parse_args()
    labels,_,_,summary = load_prepared(args.prepared)
    checkpoint,signature = load_country_baseline(args.source,labels,summary)
    source = Path(args.source)
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    destination = output/'best.pt'
    digest = file_sha256(source)
    if destination.exists() and file_sha256(destination)!=digest:
        raise ValueError('Refusing to overwrite another baseline')
    if not destination.exists():
        shutil.copyfile(source,destination)
    if file_sha256(destination)!=digest:
        raise ValueError('Baseline copy checksum differs')
    info = {'source':str(source),'checkpoint':str(destination),'sha256':digest,
            'state_signature':signature,'epoch':checkpoint['epoch']+1,'labels':len(labels),
            'best_validation_macro_f1':checkpoint['best_score'],
            'best_validation_top1':checkpoint['history'][-1]['val_top1'],
            'manifest_sha256':summary['manifest_sha256'],'smoke_run':False,
            'note':'Original torch ZIP bytes preserved, even when the supplied filename ends in .zip.'}
    atomic_json(output/'verification.json',info)
    print(json.dumps(info,indent=2),flush=True)


if __name__=='__main__':
    main()
