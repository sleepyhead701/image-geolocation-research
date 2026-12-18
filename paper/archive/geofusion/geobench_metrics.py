"""Country-ranking metrics including invalid outputs without dropping images."""
from __future__ import annotations
import json
import numpy as np
from geobaseline.metrics import BUCKETS


def parse_countries(text, labels, *, filter_invalid=False):
    """Strict schema and case-insensitive exact names; no alias/fuzzy matching.

    Two predeclared normalizations are exported: preserve original rank slots
    (primary), and discard invalid names as in EarthVision26 (sensitivity).
    A single Markdown JSON fence is accepted. No model-dependent repairs.
    """
    text=text.strip()
    if text.startswith('```') and text.endswith('```'):
        text=text.split('\n',1)[-1].rsplit('```',1)[0].strip()
    try:
        obj=json.loads(text)
        names=obj['predictions']
        if not isinstance(obj,dict) or not isinstance(names,list) or len(names)!=5 or not all(isinstance(s,str) for s in names):
            raise ValueError('Expected exactly five country strings')
    except (ValueError,KeyError,TypeError):
        return [-1]*5,{'invalid_schema':True,'invalid_names':0,'duplicates':0}
    index={s.casefold():i for i,s in enumerate(labels)}
    ids=[index.get(s.strip().casefold(),-1) for s in names]
    duplicate=len([i for i in ids if i>=0])-len({i for i in ids if i>=0})
    if filter_invalid:
        ids=[i for i in ids if i>=0]
    return (ids+[-1]*5)[:5],{'invalid_schema':False,
        'invalid_names':sum(s.strip().casefold() not in index for s in names),'duplicates':duplicate}


def ranked_metrics(targets, predictions, labels, support):
    y=np.asarray(targets,dtype=np.int64)
    ids=np.asarray(predictions,dtype=np.int64)
    k=len(labels)
    if ids.shape!=(len(y),5) or not len(y) or (y<0).any() or (y>=k).any() or (ids < -1).any() or (ids>=k).any():
        raise ValueError('Invalid label IDs, ranks, or empty evaluation')
    truth=np.bincount(y,minlength=k)
    valid_pred=ids[:,0]>=0
    predicted=np.bincount(ids[valid_pred,0],minlength=k)
    tp=np.bincount(y[ids[:,0]==y],minlength=k)
    c5=np.bincount(y[(ids==y[:,None]).any(1)],minlength=k)
    f1=np.divide(2*tp,truth+predicted,out=np.zeros(k,float),where=(truth+predicted)>0)
    supported=truth>0
    sizes=np.array([int(s['unique_images']) for s in support])
    m={'samples':len(y),'num_output_labels':k,'evaluated_labels':int(supported.sum()),
       'top1_accuracy':float(tp.sum()/len(y)),'top5_accuracy':float(c5.sum()/len(y)),
       'macro_f1_supported':float(f1[supported].mean()),
       'invalid_top1_samples':int((~valid_pred).sum()),
       'cohorts_by_unique_image_count':{}}
    for name,low,high in BUCKETS:
        mask=(sizes>=low)&(sizes<=high)
        selected=mask&supported
        m['cohorts_by_unique_image_count'][name]={'samples':int(truth[mask].sum()),
            'total_labels':int(mask.sum()),'evaluated_labels':int(selected.sum()),
            'macro_f1_supported':float(f1[selected].mean()) if selected.any() else None,
            'top1_accuracy':float(tp[mask].sum()/truth[mask].sum()) if truth[mask].sum() else None}
    pc=[{'label_id':i,'label':label,'test_support':int(truth[i]),'predicted_count':int(predicted[i]),
         'f1':float(f1[i]) if supported[i] else None} for i,label in enumerate(labels)]
    return m,pc
