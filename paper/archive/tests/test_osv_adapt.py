import copy
import csv
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image
import pytest
import torch

from geobaseline.io import file_sha256
from geofusion.osv_range_zip import RangeFile,RemoteZip
from geofusion.osv_spatial_data import spatial_clear,tile_role,sample_metadata,xyz
from geofusion.osv_adapt import train_global,train_local,joint_rows,GLOBAL,LOCAL
from geofusion.foundation_train import CountryHead
from geofusion.streetclip_adapt import LoRALinear


torch.set_num_threads(1)


def test_spatial_buffer_is_geodesic_and_wraps_dateline():
    assert spatial_clear([[0,.02]],[[0,0]])[0]
    assert not spatial_clear([[0,.008]],[[0,0]])[0]
    assert not spatial_clear([[0,-179.999]],[[0,179.999]])[0]
    from scipy.spatial import cKDTree
    tree=cKDTree(xyz([[0,0]]))
    assert spatial_clear([[0,.02]],tree)[0]


def test_spatial_sampler_rejects_shared_sequences_and_protects_test(tmp_path):
    fields=['id','country','latitude','longitude','sequence','creator_username','creator_id']
    def row(i,lat,lon,seq):return dict(zip(fields,[str(i),'FR',str(lat),str(lon),seq,'author','1']))
    train=[]
    for i in range(100):
        train.append(row(i,10+i*.2,10+i*.2,f'seq{i}'))
    roles={role:next(r for r in train if tile_role(float(r['latitude']),float(r['longitude']))[1]==role) for role in (1,2)}
    roles[1]['sequence']='cross';roles[2]['sequence']='cross'
    train[0]['creator_username']='author with\na quoted newline'
    train.append(row(100,0,0,'near_test'))
    train.append(row(101,50,50,'protected_sequence'))
    test=[row(999,0,0,'protected_sequence')]
    for name,records in [('train.csv',train),('test.csv',test)]:
        with (tmp_path/name).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
    selected=sample_metadata(tmp_path/'train.csv',tmp_path/'test.csv',tmp_path/'out',5,3,expected_rows=len(train))
    assert 'cross' not in {r['sequence'] for r in selected}
    assert 'protected_sequence' not in {r['sequence'] for r in selected}
    assert '100' not in {r['id'] for r in selected}
    assert {r['candidate_split'] for r in selected}=={'train','val'}
    assert sample_metadata(tmp_path/'train.csv',tmp_path/'test.csv',tmp_path/'out',5,3,expected_rows=len(train))
    # Default production path counts actual records, not physical CSV lines.
    automatic=tmp_path/'automatic'
    assert sample_metadata(tmp_path/'train.csv',tmp_path/'test.csv',automatic,5,3)
    proof=json.loads((automatic/'sampling_complete.json').read_text())
    assert proof['official_train_rows']==len(train)
    assert proof['plan']['expected_metadata_rows'] is None
    with pytest.raises(ValueError,match=f'parsed {len(train)}, expected {len(train)+1}; header excluded'):
        sample_metadata(tmp_path/'train.csv',tmp_path/'test.csv',tmp_path/'wrong_header_count',5,3,expected_rows=len(train)+1)


def test_remote_zip_reads_exact_members_and_enforces_range_metadata(monkeypatch):
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,'w',zipfile.ZIP_DEFLATED) as z:z.writestr('00/123.jpg',b'imagebytes'*100)
    content=buffer.getvalue()
    class Response:
        def __init__(self,left,right):
            self.status_code=206;self.headers={'Content-Range':f'bytes {left}-{right}/{len(content)}'}
            self.raw=io.BytesIO(content[left:right+1]);self.url='https://example.test/blob'
        def __enter__(self):return self
        def __exit__(self,*args):return None
        def raise_for_status(self):pass
    class Session:
        def get(self,url,headers,**kwargs):
            left,right=map(int,headers['Range'].removeprefix('bytes=').split('-'))
            return Response(left,right)
        def close(self):pass
    monkeypatch.setattr('geofusion.osv_range_zip.requests.Session',Session)
    remote=RemoteZip('https://example.test/source',len(content))
    found=remote.selected({'123'})
    assert len(found)==1 and remote.read(found[0][1])==b'imagebytes'*100
    remote.close()
    reader=RangeFile('https://example.test/source',len(content))
    with pytest.raises(ValueError,match='outside'):reader.seek(len(content)+1)


def test_replay_excludes_original_val_and_test():
    osv=[{'split':'train','relative_path':'new.jpg','label_id':0}]
    old=[{'split':s,'relative_path':s+'.jpg','label_id':0} for s in ('train','val','test')]
    rows=joint_rows(osv,old)
    assert len(rows)==2 and rows[-1]['relative_path']=='old/train.jpg'


def test_global_mid_epoch_resume_matches_full_training(tmp_path,monkeypatch):
    import geofusion.osv_adapt as task
    torch.manual_seed(406)
    root=tmp_path/'images';root.mkdir();(root/'old').mkdir()
    rows=[]
    for i in range(18):
        p=root/'old'/f'{i}.png';Image.new('RGB',(40,20),(i*8+1,90,30)).save(p)
        rows.append({'relative_path':'old/'+p.name,'sha256':file_sha256(p),'label_id':str(i%3),
                     'split':'train' if i<12 else 'val','domain':'old'})
    model=LoRALinear(torch.nn.Linear(4,4),rank=2,alpha=4)
    head=CountryHead(4,3)
    initial_model=copy.deepcopy(model);initial_head=copy.deepcopy(head)
    def encode(images,model,*args):
        x=torch.tensor([[im.getpixel((0,0))[0]/255,im.getpixel((0,0))[1]/255,.5,1.] for im in images])
        return torch.nn.functional.normalize(model(x),dim=1)
    monkeypatch.setattr(task,'encode_train',encode)
    config=dict(GLOBAL,epochs=2,patience=9,micro_batch=2,effective_batch=4,workers=0,checkpoint_steps=1)
    labels=['0','1','2'];support=[{'label':i,'train':'4','unique_images':'20'} for i in labels]
    common=(None,root,rows,labels,support,torch.device('cpu'),{'test':'resume'})
    full=train_global(tmp_path/'full',406,model,head,*common,config=config)
    save=task.save_checkpoint
    def interrupt(path,state):
        save(path,state)
        if Path(path).name=='last.pt' and state.get('offset',0)>0:raise RuntimeError('interrupted')
    monkeypatch.setattr(task,'save_checkpoint',interrupt)
    with pytest.raises(RuntimeError,match='interrupted'):
        train_global(tmp_path/'resume',406,initial_model,initial_head,*common,config=config)
    monkeypatch.setattr(task,'save_checkpoint',save)
    resumed=train_global(tmp_path/'resume',406,initial_model,initial_head,*common,config=config)
    assert full['selected_epoch']==resumed['selected_epoch'] and full['val_macro_f1']==resumed['val_macro_f1']
    a=torch.load(tmp_path/'full/last.pt',weights_only=True);b=torch.load(tmp_path/'resume/last.pt',weights_only=True)
    for group in ('head','adapters'):
        for key in a[group]:torch.testing.assert_close(a[group][key],b[group][key],rtol=0,atol=0)


def test_local_warmstart_and_zero_lambda_control(tmp_path):
    torch.manual_seed(407)
    head=CountryHead(4,6).eval().requires_grad_(False)
    old=CountryHead(4,6).eval().requires_grad_(False)
    x=torch.nn.functional.normalize(torch.randn(24,4,4),dim=-1)
    y=torch.arange(24)%6;base=head(x.mean(1))
    labels=[str(i) for i in range(6)]
    support=[{'label':i,'train':'4','unique_images':'20'} for i in labels]
    result=train_local(tmp_path,406,head,old,(x,y,base),(x,y,base),labels,support,[4]*6,
                      torch.device('cpu'),{'initial_local':'verified'},config=dict(LOCAL,epochs=2,batch_size=8))
    assert result['epoch'] in (0,1,2) and result['weight']>=0
    assert all(p.grad is None for p in old.parameters())
