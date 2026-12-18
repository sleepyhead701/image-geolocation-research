"""Audit actual train-only subsets and prepare a matched random data control."""
import copy
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from geobaseline.io import file_sha256,load_json,load_prepared,save_csv
from geofusion.lt_soups_sampling import build_subsets
from geofusion.lt_soups_suite import validate_subsets


def coverage(x,selected):
    if len(selected)==len(x):return 0.
    with threadpool_limits(limits=2):
        similarities=x@x[selected].T
    return float(np.maximum(0.,1-similarities.max(axis=1)).mean())


if __name__=='__main__':
    output=ROOT/'artifacts/lt_soups_geolocation_20261201'
    config=load_json(ROOT/'configs/lt_soups_geolocation.json')
    labels,rows,support,data=load_prepared(ROOT/'artifacts/streetclip_visual_split_20261110')
    inputs=ROOT/'research/lt_soups_inputs_20261201'
    proof=load_json(inputs/'verified_inputs.json')
    marker=validate_subsets(output/'subsets',rows,labels,config,proof['sha256']['features.npy'])
    ids=[i for i,r in enumerate(rows) if r['split']=='train'];train=[rows[i] for i in ids]
    x=np.load(inputs/'features.npy',mmap_mode='r')[ids].copy()
    x/=np.linalg.norm(x,axis=1,keepdims=True)
    random_config=copy.deepcopy(config);random_config['sampling']='random'
    (output/'random_control_config.json').write_text(json.dumps(random_config,indent=2)+'\n',encoding='utf-8')
    random=build_subsets(output/'random_control_subsets',train,x,labels,random_config,marker['spec']['provenance'])
    diagnostics=[]
    for entry in marker['subsets']:
        selected=load_json(output/'subsets'/entry['file'])
        other=next(r for r in random['subsets'] if r['cap']==entry['cap'] and r['branch']==entry['branch'])
        control=load_json(output/'random_control_subsets'/other['file'])
        for class_id,label in enumerate(labels):
            members=[i for i,r in enumerate(train) if int(r['label_id'])==class_id]
            local={i:j for j,i in enumerate(members)}
            chosen=[i for i in selected['train_indices'] if i in local]
            rchosen=[i for i in control['train_indices'] if i in local]
            assert len(chosen)==len(rchosen)==min(entry['cap'],len(members))
            diagnostics.append({'cap':entry['cap'],'branch':entry['branch'],'label':label,
                'train_images':len(members),'selected':len(chosen),
                'kmeans_mean_nearest_cosine_distance':coverage(x[members],[local[i] for i in chosen]),
                'random_mean_nearest_cosine_distance':coverage(x[members],[local[i] for i in rchosen]),
                'kmeans_visual_groups':len({train[i]['group_id'] for i in chosen}),
                'random_visual_groups':len({train[i]['group_id'] for i in rchosen})})
    save_csv(output/'sampling_coverage_train_only.csv',diagnostics,list(diagnostics[0]))
    result={'train_only':True,'test_or_validation_used':False,'main_subsets':len(marker['subsets']),
        'main_subsets_sha256':file_sha256(output/'subsets/complete.json'),
        'random_control_training_submitted':False,'diagnostics_sha256':file_sha256(output/'sampling_coverage_train_only.csv'),
        'by_cap':[]}
    for cap in config['caps']:
        group=[r for r in diagnostics if r['cap']==cap]
        denom=sum(r['train_images'] for r in group)
        result['by_cap'].append({'cap':cap,**{name:sum(r[name]*r['train_images'] for r in group)/denom
            for name in ('kmeans_mean_nearest_cosine_distance','random_mean_nearest_cosine_distance')}})
    (output/'sampling_audit.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result))
