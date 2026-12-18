import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch
from torch.utils.data import DataLoader as TorchLoader

from geobaseline.io import file_sha256, save_csv
from geofusion.foundation_train import CountryHead
from geofusion.residual_cache import atomic_json
import geofusion.external_evaluate as task


torch.set_num_threads(1)


def journal_record(path):
    return {'relative_path':path,'global_ids':[123,4,3,2,1],'rerank_ids':[4,123,3,2,1],
            'global_scores':[9.,4.,3.,2.,1.],'rerank_scores':[10.,9.,3.,2.,1.]}


def test_journal_resume_discards_torn_tail_but_rejects_wrong_dataset(tmp_path):
    rows=[{'relative_path':'a.jpg'},{'relative_path':'b.jpg'}]
    path=tmp_path/'predictions.jsonl'
    first=(json.dumps(journal_record('a.jpg'))+'\n').encode()
    path.write_bytes(first+b'{"relative_path":"b')
    assert len(task.load_journal(path,rows))==1
    assert path.read_bytes()==first
    with pytest.raises(ValueError,match='different dataset'):
        task.load_journal(path,[{'relative_path':'other.jpg'}])
    invalid=journal_record('a.jpg');invalid['rerank_ids']=[123,4,3,2,0]
    path.write_text(json.dumps(invalid)+'\n')
    with pytest.raises(ValueError,match='expanded'):
        task.load_journal(path,rows)


def test_external_manifest_keeps_all_trained_output_labels_and_checks_hashes(tmp_path):
    labels=[f'label{i}' for i in range(124)]
    rows=[{'id':'1','relative_path':'images_selected/1.jpg','sha256':'dummy','label_id':0,'label':labels[0],'split':'test'}]
    save_csv(tmp_path/'manifest.csv',rows,list(rows[0]))
    atomic_json(tmp_path/'labels.json',labels)
    proof={'kept_images':1,'sha256':{n:file_sha256(tmp_path/n) for n in ('manifest.csv','labels.json')}}
    atomic_json(tmp_path/'complete.json',proof)
    loaded,_=task.load_external(tmp_path,labels)
    assert len(loaded)==1
    with pytest.raises(ValueError,match='124 output'):
        task.load_external(tmp_path,labels[:1])
    (tmp_path/'manifest.csv').write_text('changed')
    with pytest.raises(ValueError,match='source changed'):
        task.load_external(tmp_path,labels)


def test_predictions_keep_country_123_competing_and_resume_without_labels(tmp_path,monkeypatch):
    data=tmp_path/'data';data.mkdir()
    rows=[]
    for i in range(3):
        p=data/f'{i}.png'
        Image.new('RGB',(80,40),(10+i,20,30)).save(p)
        rows.append({'id':str(i),'relative_path':p.name,'sha256':file_sha256(p),'label_id':0})
    def features(images,*args):
        x=torch.tensor([[im.width/100,im.height/100,1.,.5] for im in images])
        return torch.nn.functional.normalize(x,dim=1)
    monkeypatch.setattr(task,'clip_views',features)
    monkeypatch.setattr(task,'DataLoader',lambda *a,**kw:TorchLoader(*a,**dict(kw,num_workers=0)))
    head=CountryHead(4,124,'linear').eval().requires_grad_(False)
    with torch.no_grad():
        head.linear.weight.zero_();head.linear.bias.copy_(torch.arange(124,dtype=torch.float32))
    local=CountryHead(4,124).eval().requires_grad_(False)
    args=(rows,data,None,None,head,local,.5,torch.device('cpu'),{'seed':406},'fixed-ui-plus-footer')
    full=task.predict_seed(tmp_path/'full',*args)
    assert len(full)==3 and all(r['global_ids'][0]==123 for r in full)
    assert all(set(r['global_ids'])==set(r['rerank_ids']) for r in full)
    directory=tmp_path/'resumed';directory.mkdir()
    atomic_json(directory/'spec.json',{'seed':406})
    (directory/'predictions.jsonl').write_text(json.dumps(full[0])+'\n'+json.dumps(full[1])[:8])
    for row in rows:row['label_id']=120  # ground truth must never affect inference
    resumed=task.predict_seed(directory,*args)
    assert resumed==full
    assert all(p.grad is None for p in head.parameters())
