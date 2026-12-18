import csv
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import zlib

from PIL import Image
import pytest
import torch

from geobaseline.io import file_sha256
from geofusion.foundation_train import CountryHead
from geofusion.osv_adapt import GLOBAL,train_global
from geofusion.osv_100k_data import balanced_exact,check_split
from geofusion.osv_100k_train import only_osv_rows,baseline_subset
from geofusion.streetclip_adapt import LoRALinear


def test_exact_balanced_sampling_fills_small_countries_without_replacement():
    rows=[{'id':f'{label}{i}','label':label} for label,n in [('A',2),('B',20),('C',20)] for i in range(n)]
    sampled=balanced_exact(rows,11,'fixed')
    counts={label:sum(r['label']==label for r in sampled) for label in ('A','B','C')}
    assert len(sampled)==11 and len({r['id'] for r in sampled})==11
    assert counts['A']==2 and sorted([counts['B'],counts['C']])==[4,5]
    assert sampled==balanced_exact(list(reversed(rows)),11,'fixed')
    with pytest.raises(ValueError,match='only 42'):balanced_exact(rows,43,'fixed')
    with pytest.raises(ValueError,match='Duplicate'):balanced_exact(rows+[rows[0]],11,'fixed')


def record(i,lat,lon,tile):
    return {'id':str(i),'sha256':hashlib.sha256(str(i).encode()).hexdigest(),'sequence':f'seq{i}',
            'latitude':str(lat),'longitude':str(lon),'tile':tile}


def test_split_rejects_duplicate_images_shared_sequences_and_nearby_places():
    train=[record(1,0,0,'0:0')];val=[record(2,1,1,'10:10')];test=[record(3,2,2,'20:20')]
    assert check_split(train,val,test)['all_split_pairs_buffer_m']==1000
    with pytest.raises(ValueError,match='Shared sha256'):
        check_split(train,[dict(val[0],sha256=train[0]['sha256'])],test)
    with pytest.raises(ValueError,match='Shared sequence'):
        check_split(train,val,[dict(test[0],sequence=val[0]['sequence'])])
    with pytest.raises(ValueError,match='GPS buffer'):
        check_split([record(1,0,.099,'0:0')],[record(2,0,.101,'0:1')],test)


def test_osv_only_training_excludes_old_images_and_test():
    rows=[{'domain':'osv','split':'train','relative_path':'1.jpg'},{'domain':'osv','split':'val','relative_path':'2.jpg'}]
    assert [r['relative_path'] for r in only_osv_rows(rows)]==['osv_train/1.jpg','osv_train/2.jpg']
    with pytest.raises(ValueError,match='Only OSV'):only_osv_rows(rows+[dict(rows[0],domain='old')])
    with pytest.raises(ValueError,match='Only OSV'):only_osv_rows([dict(rows[0],split='test')])


def test_baseline_subset_preserves_order_and_checks_coverage(tmp_path):
    path=tmp_path/'predictions.jsonl'
    data=[{'relative_path':name,'global_ids':[0,1,2,3,4],'rerank_ids':[1,0,2,4,3]} for name in ('a.jpg','b.jpg','c.jpg')]
    path.write_text(''.join(json.dumps(r)+'\n' for r in data))
    assert [r['relative_path'] for r in baseline_subset(path,[{'relative_path':'c.jpg'},{'relative_path':'a.jpg'}])]==['c.jpg','a.jpg']
    with pytest.raises(ValueError,match='lacks'):baseline_subset(path,[{'relative_path':'missing.jpg'}])
    data[0]['rerank_ids']=[5,1,2,3,4];path.write_text(''.join(json.dumps(r)+'\n' for r in data))
    with pytest.raises(ValueError,match='Top5'):baseline_subset(path,[{'relative_path':'a.jpg'}])


def test_missing_osv_classes_require_explicit_prior_floor(tmp_path,monkeypatch):
    import geofusion.osv_adapt as module
    root=tmp_path/'images';root.mkdir();(root/'old').mkdir();rows=[]
    for i in range(10):
        path=root/'old'/f'{i}.png';Image.new('RGB',(20,10),(20+i*10,80,30)).save(path)
        rows.append({'relative_path':'old/'+path.name,'sha256':file_sha256(path),
                     'label_id':str(i%2 if i<8 else 3),'split':'train' if i<8 else 'val'})
    def encode(images,model,*args):
        x=torch.tensor([[im.getpixel((0,0))[0]/255,.3,.5,1.] for im in images])
        return torch.nn.functional.normalize(model(x),dim=1)
    monkeypatch.setattr(module,'encode_train',encode)
    model=LoRALinear(torch.nn.Linear(4,4),rank=2,alpha=4);head=CountryHead(4,4)
    labels=[str(i) for i in range(4)];support=[{'label':s,'train':'4','unique_images':'20'} for s in labels]
    config=dict(GLOBAL,epochs=1,workers=0,micro_batch=2,effective_batch=4,checkpoint_steps=1)
    with pytest.raises(ValueError,match='prior-count floor'):
        train_global(tmp_path/'strict',406,model,head,None,root,rows,labels,support,torch.device('cpu'),{},config=config)
    result=train_global(tmp_path/'floored',406,model,head,None,root,rows,labels,support,torch.device('cpu'),{},
                        config=dict(config,prior_count_floor=1))
    assert result['spec']['config']['prior_count_floor']==1


def test_train_image_reuse_still_checks_zip_crc(tmp_path,monkeypatch):
    import geofusion.osv_spatial_data as module
    raw=b'verified archived image bytes';reuse=tmp_path/'reuse';reuse.mkdir();(reuse/'123.jpg').write_bytes(raw)
    entry=SimpleNamespace(file_size=len(raw),CRC=zlib.crc32(raw)&0xffffffff)
    class Archive:
        def __init__(self,*args):pass
        def selected(self,ids):assert ids=={'123'};return [('123',entry)]
        def read(self,entry):raise AssertionError('A verified cached member should not be downloaded again')
        def close(self):pass
    monkeypatch.setattr(module,'RemoteZip',Archive)
    registry=tmp_path/'source.json';registry.write_text(json.dumps({'revision':module.REVISION,'files':[
        {'rfilename':'images/train/00.zip','size':100,'lfs':{'sha256':'pinned-archive-digest'}}]}))
    output=tmp_path/'output'
    inventory=module.fetch_candidates(registry,[{'id':'123'}],output,reuse_roots=[reuse])
    assert (output/'123.jpg').read_bytes()==raw
    assert inventory['123']['sha256']==hashlib.sha256(raw).hexdigest()
