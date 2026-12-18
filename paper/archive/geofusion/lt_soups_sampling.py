"""Train-only per-class K-Means representatives with auditable real image IDs."""
from collections import Counter
from pathlib import Path

import numpy as np
import sklearn
from sklearn.cluster import KMeans, MiniBatchKMeans
from threadpoolctl import threadpool_limits

from geobaseline.io import file_sha256, load_json, save_csv
from .cache import canonical_hash
from .residual_cache import atomic_json


def validate_train(rows,features,classes):
    if not rows or any(row['split']!='train' for row in rows):
        raise ValueError('Subset/clustering accepts train records only')
    if features.ndim!=2 or len(features)!=len(rows) or not np.isfinite(features).all():
        raise ValueError('Train embeddings do not match train records')
    if {int(r['label_id']) for r in rows}!=set(range(classes)):
        raise ValueError('Every subset must retain every class')
    if len({r['relative_path'] for r in rows})!=len(rows):
        raise ValueError('Repeated train image')


def representatives(features,count,seed,config):
    """One nearest REAL assigned image per occupied cluster, then diverse fill."""
    x=np.asarray(features,dtype=np.float32)
    if not 1<=count<=len(x):raise ValueError('Invalid class budget')
    if count==len(x):return np.arange(len(x)),{'algorithm':'keep_all','occupied_clusters':len(x)}
    norm=np.linalg.norm(x,axis=1,keepdims=True)
    if (norm==0).any():raise ValueError('Zero pretrained embedding')
    x=x/norm
    minibatch=len(x)>config['minibatch_threshold'] and count>256
    kwargs={'n_clusters':count,'n_init':config['n_init'],'max_iter':config['max_iter'],'random_state':seed}
    if minibatch:
        model=MiniBatchKMeans(**kwargs,batch_size=config['batch_size'],reassignment_ratio=0.)
    else:model=KMeans(**kwargs,algorithm='lloyd')
    with threadpool_limits(limits=2):model.fit(x)
    assignments=model.labels_
    chosen=[]
    for cluster in sorted(set(assignments.tolist())):
        ids=np.flatnonzero(assignments==cluster)
        distances=((x[ids]-model.cluster_centers_[cluster])**2).sum(1)
        chosen.append(int(ids[np.argmin(distances)]))
    occupied=len(chosen)
    # Empty clusters are possible for identical embeddings. Keep the requested
    # real-image budget, choosing the farthest remaining actual example.
    nearest=np.full(len(x),np.inf,dtype=np.float32)
    for index in chosen:nearest=np.minimum(nearest,((x-x[index])**2).sum(1))
    nearest[chosen]=-np.inf
    while len(chosen)<count:
        index=int(nearest.argmax())
        chosen.append(index)
        nearest=np.minimum(nearest,((x-x[index])**2).sum(1));nearest[chosen]=-np.inf
    return np.array(sorted(chosen)),{'algorithm':type(model).__name__,'occupied_clusters':occupied,
        'empty_cluster_fills':count-occupied,'inertia':float(model.inertia_)}


def build_subsets(directory,rows,features,labels,config,provenance):
    validate_train(rows,features,len(labels))
    directory=Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    counts=Counter(int(r['label_id']) for r in rows)
    spec={'train_paths_sha256':canonical_hash([r['relative_path'] for r in rows]),
        'train_image_sha256':canonical_hash([r['sha256'] for r in rows]),'provenance':provenance,
        'caps':config['caps'],'members_per_cap':config['members_per_cap'],
        'sampling_seed':config['sampling_seed'],'sampling':config['sampling'],'kmeans':config['kmeans'],
        'sklearn':sklearn.__version__,'source_sha256':file_sha256(__file__)}
    marker=directory/'complete.json'
    if marker.exists():
        prior=load_json(marker)
        if prior['spec']!=spec:raise ValueError('Subset plan changed')
        for member in prior['subsets']:
            if file_sha256(directory/member['file'])!=member['sha256']:raise ValueError('Subset IDs changed')
        return prior
    budgets=[];subsets=[]
    for cap in config['caps']:
        for branch in range(config['members_per_cap']):
            name=f'cap_{cap}_member_{branch}'
            selected=[];details=[]
            for class_id,label in enumerate(labels):
                ids=np.array([i for i,r in enumerate(rows) if int(r['label_id'])==class_id])
                target=min(cap,len(ids))
                seed=(config['sampling_seed']+cap*1009+branch*9176+class_id*37)%(2**32)
                if config['sampling']=='random':
                    chosen=np.sort(np.random.default_rng(seed).choice(len(ids),target,replace=False))
                    detail={'algorithm':'random_without_replacement'}
                else:chosen,detail=representatives(features[ids],target,seed,config['kmeans'])
                selected.extend(ids[chosen].tolist())
                details.append({'label':label,'class_id':class_id,'original_train':len(ids),
                    'selected':target,'seed':seed,**detail})
            selected=sorted(selected)
            selected_rows=[rows[i] for i in selected]
            actual=Counter(int(r['label_id']) for r in selected_rows)
            assert len(actual)==len(labels) and all(actual[c]==min(counts[c],cap) for c in actual)
            file=name+'.json'
            atomic_json(directory/file,{'name':name,'cap':cap,'branch':branch,
                'train_indices':selected,'relative_paths':[r['relative_path'] for r in selected_rows],
                'class_counts':[actual[i] for i in range(len(labels))],
                'per_class':details,'spec_sha256':canonical_hash(spec)})
            subsets.append({'name':name,'cap':cap,'branch':branch,'images':len(selected),
                'classes':len(actual),'imbalance_ratio':max(actual.values())/min(actual.values()),
                'file':file,'sha256':file_sha256(directory/file)})
            print({'stage':'subset_complete',**subsets[-1]},flush=True)
        budgets.extend({'label':labels[c],'label_id':c,'train':counts[c],'cap':cap,'selected':min(cap,counts[c])}
                       for c in range(len(labels)))
    save_csv(directory/'class_budgets.csv',budgets,list(budgets[0]))
    result={'spec':spec,'full_train_images':len(rows),'classes':len(labels),'subsets':subsets}
    atomic_json(marker,result)
    return result
