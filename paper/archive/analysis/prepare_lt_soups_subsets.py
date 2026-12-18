"""Prepare actual GeoGuessr subsets locally from hash-verified pretrained features."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geobaseline.io import file_sha256,load_json,load_prepared
from geofusion.geobench_train import verify_frozen_cache
from geofusion.lt_soups_sampling import build_subsets


if __name__=='__main__':
    directory=ROOT/'research/lt_soups_inputs_20261201'
    proof=load_json(directory/'verified_inputs.json')
    for name,digest in proof['sha256'].items():
        if file_sha256(directory/name)!=digest:raise ValueError('Downloaded pretrained cache changed')
    labels,rows,support,summary=load_prepared(ROOT/'artifacts/streetclip_visual_split_20261110')
    meta=verify_frozen_cache(directory,rows,proof['metadata']['spec']['weights'])
    indices=[i for i,row in enumerate(rows) if row['split']=='train']
    train_rows=[rows[i] for i in indices]
    features=np.load(directory/'features.npy',mmap_mode='r')[indices].copy()
    config=load_json(ROOT/'configs/lt_soups_geolocation.json')
    result=build_subsets(ROOT/'artifacts/lt_soups_geolocation_20261201/subsets',train_rows,features,labels,config,
        {'manifest_sha256':summary['manifest_sha256'],'frozen_features_sha256':proof['sha256']['features.npy'],
         'pretrained_revision':proof['metadata']['spec']['weights']['spec']['revision'],
         'cache_fingerprint':meta['fingerprint'],'features_fit':'Only 34997 train rows enter clustering'})
    print(json.dumps(result))
