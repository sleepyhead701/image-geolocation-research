"""Hash-verified and resumable image-only feature cache for frozen encoders."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps
import torch
from torch.utils.data import DataLoader,Dataset,Subset

from geobaseline.io import file_sha256
from geobaseline.preprocessing import PREPROCESSING_VERSION
from .cache import canonical_hash
from .residual_cache import atomic_json
from .foundation_backbones import MODELS,FOUNDATION_VERSION,load_encoder,encode


class RawImages(Dataset):
    def __init__(self,root,rows):self.root,self.rows=Path(root),rows
    def __len__(self):return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        data=(self.root/row['relative_path']).read_bytes()
        if hashlib.sha256(data).hexdigest()!=row['sha256']:
            raise ValueError('Raw image differs from fixed manifest: '+row['relative_path'])
        with Image.open(io.BytesIO(data)) as raw:image=ImageOps.exif_transpose(raw).convert('RGB')
        return image,index


def collate_images(batch):return [x[0] for x in batch],[x[1] for x in batch]


def cache_features(key,model_dir,root,rows,summary,output,device,batch_size=16,workers=4,smoke=False,
                   *,view_encoder=None,view_spec=None):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    implementation={name:file_sha256(Path(__file__).with_name(name)) for name in
                    ['foundation_backbones.py','foundation_cache.py']}
    spec={'version':FOUNDATION_VERSION,'model':MODELS[key],
          'weights':json.loads((Path(model_dir)/'verified_weights.json').read_text()),
          'manifest_sha256':summary['manifest_sha256'],'paths_sha256':canonical_hash([r['relative_path'] for r in rows]),
          'preprocessing_version':PREPROCESSING_VERSION,'preprocessing_sha256':file_sha256(Path(__file__).resolve().parents[1]/'geobaseline/preprocessing.py'),
          'normalization':'per-image L2, no fitted validation/test statistics','amp':'float16',
          'implementation':implementation,'smoke_run':smoke}
    if (view_encoder is None) != (view_spec is None):
        raise ValueError('Custom views require both an encoder and a provenance specification')
    if view_spec is not None:
        spec['view'] = view_spec
    encode_batch = encode if view_encoder is None else view_encoder
    fingerprint=canonical_hash(spec)
    prior=output/'spec.json';complete=output/'complete.json'
    if prior.exists() and json.loads(prior.read_text())!=spec:raise ValueError('Feature cache spec changed')
    atomic_json(prior,spec)
    if complete.exists():
        meta=json.loads(complete.read_text())
        if meta['fingerprint']!=fingerprint:raise ValueError('Feature fingerprint mismatch')
        for name,digest in meta['sha256'].items():
            if file_sha256(output/name)!=digest:raise ValueError('Feature cache modified: '+name)
        return meta
    progress_path=output/'progress.json'
    progress=json.loads(progress_path.read_text()) if progress_path.exists() else {'completed':0,'fingerprint':fingerprint}
    if progress['fingerprint']!=fingerprint:raise ValueError('Cache resume spec differs')
    done=progress['completed']
    if not 0<=done<=len(rows):raise ValueError('Invalid feature progress')
    model,processor=load_encoder(key,model_dir,device)
    loader=DataLoader(Subset(RawImages(root,rows),list(range(done,len(rows)))),batch_size=batch_size,
                      shuffle=False,num_workers=workers,collate_fn=collate_images)
    features=None
    path=output/'features.npy'
    if path.exists():features=np.load(path,mmap_mode='r+')
    if done and features is None:raise ValueError('Cache progress exists without features')
    print(json.dumps({'stage':'feature_cache','encoder':key,'recovered':done,'total':len(rows)}),flush=True)
    for step,(images,indices) in enumerate(loader):
        if indices[0]!=done:raise RuntimeError('Feature row order differs')
        values=encode_batch(key,images,model,processor,device).cpu().numpy()
        if features is None:
            features=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(rows),values.shape[1]))
        if features.shape!=(len(rows),values.shape[1]):raise ValueError('Feature shape differs on resume')
        features[done:done+len(indices)]=values
        done+=len(indices)
        features.flush()
        atomic_json(progress_path,{'completed':done,'fingerprint':fingerprint})
        if step==0 or (step+1)%100==0 or done==len(rows):
            print(json.dumps({'stage':'feature_cache','encoder':key,'completed':done,'total':len(rows)}),flush=True)
    if done!=len(rows) or features is None:raise RuntimeError('Incomplete features')
    atomic_json(output/'paths.json',[r['relative_path'] for r in rows])
    meta={'fingerprint':fingerprint,'spec':spec,'images':len(rows),'dimension':features.shape[1],
          'sha256':{name:file_sha256(output/name) for name in ['features.npy','paths.json']}}
    atomic_json(complete,meta)
    del model,features
    if device.type=='cuda':torch.cuda.empty_cache()
    return meta
