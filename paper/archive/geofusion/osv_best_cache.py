"""Resumable, label-free dense feature cache for the OSV transfer experiment."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader,Subset
from geobaseline.io import file_sha256,load_json
from .cache import canonical_hash
from .foundation_cache import collate_images
from .osv_adapt import MixedImages
from .osv_best_views import dense_features
from .residual_cache import atomic_json

KEYS=('uniform_dense','xai_dense')


def build_dense_cache(directory,root,rows,model,head,processor,device,spec,old_global,*,batch_size=4,workers=4):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    fingerprint=canonical_hash(spec)
    if (directory/'spec.json').exists() and load_json(directory/'spec.json')!=spec:
        raise ValueError('OSV dense-cache specification changed')
    atomic_json(directory/'spec.json',spec)
    marker=directory/'complete.json'
    if marker.exists():
        meta=load_json(marker)
        if meta['fingerprint']!=fingerprint or meta['images']!=len(rows):raise ValueError('Wrong OSV dense cache')
        for name,digest in meta['sha256'].items():
            if file_sha256(directory/name)!=digest:raise ValueError('OSV dense cache changed: '+name)
        return meta
    progress_path=directory/'progress.json'
    progress=load_json(progress_path) if progress_path.exists() else {'completed':0,'fingerprint':fingerprint}
    done=progress['completed']
    if progress['fingerprint']!=fingerprint or not 0<=done<=len(rows):raise ValueError('Invalid dense-cache progress')
    arrays={key:np.load(directory/(key+'.npy'),mmap_mode='r+') for key in KEYS if (directory/(key+'.npy')).exists()}
    if done and len(arrays)!=len(KEYS):raise ValueError('Committed OSV dense cache is missing arrays')
    if old_global.shape[0]!=len(rows):raise ValueError('OSV global cache has different rows')
    loader=DataLoader(Subset(MixedImages(root,rows),range(done,len(rows))),batch_size=batch_size,
        shuffle=False,num_workers=workers,collate_fn=collate_images)
    import json
    print(json.dumps({'stage':'osv_dense_features','seed':spec['seed'],'completed':done,'total':len(rows)}),flush=True)
    for step,(images,indices) in enumerate(loader):
        if indices!=list(range(done,done+len(images))):raise ValueError('Dense-cache row order changed')
        expected=torch.from_numpy(old_global[indices].copy()).to(device)
        values=dense_features(images,model,processor,head,device,expected)
        if set(values)!=set(KEYS):raise ValueError('Unexpected dense-cache feature family')
        for key,value in values.items():
            if value.shape!=(len(images),1,old_global.shape[1]) or not np.isfinite(value).all():
                raise ValueError('Invalid OSV dense-cache shape')
            if key not in arrays:
                arrays[key]=np.lib.format.open_memmap(directory/(key+'.npy'),mode='w+',dtype='float32',
                    shape=(len(rows),1,old_global.shape[1]))
            if arrays[key].shape!=(len(rows),1,old_global.shape[1]):raise ValueError('Dense-cache shape changed on resume')
            arrays[key][done:done+len(images)]=value;arrays[key].flush()
        done+=len(images);atomic_json(progress_path,{'completed':done,'fingerprint':fingerprint})
        if step==0 or (step+1)%100==0 or done==len(rows):
            print(json.dumps({'stage':'osv_dense_features','seed':spec['seed'],'completed':done,'total':len(rows)}),flush=True)
    if done!=len(rows) or len(arrays)!=len(KEYS):raise ValueError('OSV dense feature extraction incomplete')
    atomic_json(directory/'paths.json',[r['relative_path'] for r in rows])
    meta={'fingerprint':fingerprint,'images':done,'dimension':old_global.shape[1],'spec':spec,
        'sha256':{name:file_sha256(directory/name) for name in ('uniform_dense.npy','xai_dense.npy','paths.json')}}
    atomic_json(marker,meta);return meta


def split_dense(cache,key,rows,split,device):
    cache=Path(cache)
    if key not in KEYS or load_json(cache/'paths.json')!=[r['relative_path'] for r in rows]:
        raise ValueError('Dense-cache family or row order mismatch')
    ids=[i for i,r in enumerate(rows) if r['split']==split]
    return torch.from_numpy(np.load(cache/(key+'.npy'),mmap_mode='r')[ids].copy()).to(device)
