"""Exactly 100k OSV train, 10k spatial validation, and 10k official test images."""
from __future__ import annotations

import argparse
from collections import Counter,defaultdict
import hashlib
from pathlib import Path

from geobaseline.io import file_sha256,load_json,load_prepared,read_csv,save_csv
from .osv_spatial_data import sample_metadata,fetch_candidates,audit_and_split,spatial_clear,location
from .residual_cache import atomic_json
from .streetclip_linear_la_rerank import separate_output
from .streetclip_lora_xai import relocate

TRAIN_N=100000
VAL_N=10000
TEST_N=10000
TRAIN_POOL_CAP=2000
VAL_POOL_CAP=300


def key(row,salt):
    return hashlib.sha256((salt+':'+row['id']).encode()).hexdigest(),row['id']


def balanced_exact(rows,total,salt):
    """Max-min country quotas; fill small classes first, with no replacement."""
    if len({r['id'] for r in rows})!=len(rows):raise ValueError('Duplicate image IDs in sampling pool')
    if total<=0 or len(rows)<total:raise ValueError(f'Need {total} images, only {len(rows)} candidates available')
    grouped=defaultdict(list)
    for row in rows:grouped[row['label']].append(row)
    for group in grouped.values():group.sort(key=lambda r:key(r,salt))
    labels=sorted(grouped,key=lambda label:hashlib.sha256((salt+':'+label).encode()).hexdigest())
    quota={label:0 for label in labels};remaining=total
    while remaining:
        progressed=False
        for label in labels:
            if quota[label]<len(grouped[label]):
                quota[label]+=1;remaining-=1;progressed=True
                if not remaining:break
        if not progressed:raise ValueError('Cannot meet exact sampling target')
    selected=[r for label in labels for r in grouped[label][:quota[label]]]
    return sorted(selected,key=lambda r:key(r,salt))


def check_split(train,val,test):
    """Assert independent IDs/bytes/sequences plus 1km spatial buffers."""
    for title,records in [('train',train),('val',val),('test',test)]:
        if not records:raise ValueError('Empty '+title+' split')
        for field in ('id','sha256'):
            if len({r[field] for r in records})!=len(records):raise ValueError(f'Duplicate {field} within {title}')
    for a_name,a,b_name,b in [('train',train,'val',val),('train',train,'test',test),('val',val,'test',test)]:
        for field in ('id','sha256','sequence'):
            aa={r[field] for r in a if r.get(field)};bb={r[field] for r in b if r.get(field)}
            if aa&bb:raise ValueError(f'Shared {field} across {a_name}/{b_name}')
        if not spatial_clear([location(r) for r in a],[location(r) for r in b]).all():
            raise ValueError(f'GPS buffer violated across {a_name}/{b_name}')
    if {r['tile'] for r in train}&{r['tile'] for r in val}:raise ValueError('Train/validation geographic tiles overlap')
    return {'ids_disjoint':True,'raw_bytes_disjoint':True,'sequences_disjoint':True,
            'train_val_tiles_disjoint':True,'all_split_pairs_buffer_m':1000}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','images','old-prepared','baseline-external','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--reuse-images',type=Path,action='append',default=[])
    args=parser.parse_args();args.root=args.root.resolve()
    for name in ('images','old_prepared','baseline_external','output'):
        setattr(args,name,relocate(getattr(args,name),args.root))
    reuse=[relocate(path,args.root) for path in args.reuse_images]
    separate_output(args.output,[args.images,args.old_prepared,args.baseline_external,Path(__file__).parent])
    args.output.mkdir(parents=True,exist_ok=True)
    labels,old_rows,support,old=load_prepared(args.old_prepared)
    metadata=args.root/'data/osv_train_adapt_cff33609b56b'
    external=args.root/'data/external_osv5m_cff33609b56b'
    if file_sha256(metadata/'train.csv')!='e227f37faf2102d97d10a60b0c78658e896e783b53081d0ca08eb73acdd10206':
        raise ValueError('OSV train metadata SHA256 differs')
    baseline=load_json(args.baseline_external/'complete.json')
    if baseline['trained_any_parameters'] or not baseline['original_inputs_unchanged']:
        raise ValueError('Expected a frozen OSV baseline')
    test_source=args.baseline_external/'external_final_manifest.csv'
    coverage=load_json(args.baseline_external/'external_final_coverage.json')
    if file_sha256(test_source)!=coverage['final_manifest_sha256']:raise ValueError('OSV test source changed')
    sources={p.name:file_sha256(p) for p in [Path(__file__),Path(__file__).with_name('osv_spatial_data.py'),
              Path(__file__).with_name('osv_range_zip.py'),Path(__file__).with_name('external_dedup.py')]}
    plan={'sources':sources,'old_manifest_sha256':old['manifest_sha256'],
          'train_images':TRAIN_N,'val_images':VAL_N,'test_images':TEST_N,
          'train_pool_cap':TRAIN_POOL_CAP,'val_pool_cap':VAL_POOL_CAP,
          'test_source_sha256':coverage['final_manifest_sha256'],
          'sampling':'Max-min country quotas with deterministic SHA256 order; no model-score selection',
          'training_data':'OSV only; no original-dataset replay','outputs':labels}
    if (args.output/'plan.json').exists() and load_json(args.output/'plan.json')!=plan:
        raise ValueError('Use a new directory for another 100k split')
    atomic_json(args.output/'plan.json',plan)
    if (args.output/'complete.json').exists():
        done=load_json(args.output/'complete.json')
        if any(file_sha256(args.output/name)!=sha for name,sha in done['sha256'].items()):
            raise ValueError('100k split artifacts changed')
        return
    # Seal the test subset before training-data acquisition or model training.
    test=balanced_exact(read_csv(test_source),TEST_N,'osv100k-test-406')
    save_csv(args.output/'test.csv',test,list(test[0]))
    pool=args.output/'candidate_pool';pool.mkdir(exist_ok=True)
    if (pool/'complete.json').exists():
        completed=load_json(pool/'complete.json')
        if file_sha256(pool/'manifest.csv')!=completed['manifest_sha256']:raise ValueError('Candidate pool changed')
        clean=read_csv(pool/'manifest.csv')
    else:
        candidates=sample_metadata(metadata/'train.csv',external/'test.csv',pool,TRAIN_POOL_CAP,VAL_POOL_CAP)
        inventory=fetch_candidates(metadata/'source_files.json',candidates,args.images,reuse_roots=reuse)
        clean=audit_and_split(candidates,inventory,args.images,args.root/'data/compressed_dataset',old_rows,
            external,read_csv(external/'extraction_inventory.csv'),pool,labels,TRAIN_POOL_CAP,VAL_POOL_CAP)
        atomic_json(pool/'complete.json',{'manifest_sha256':file_sha256(pool/'manifest.csv'),'images':len(clean)})
    train=balanced_exact([r for r in clean if r['split']=='train'],TRAIN_N,'osv100k-train-406')
    val=balanced_exact([r for r in clean if r['split']=='val'],VAL_N,'osv100k-val-406')
    audit=check_split(train,val,test)
    records=train+val
    save_csv(args.output/'manifest.csv',records,list(records[0]))
    atomic_json(args.output/'labels.json',labels)
    train_counts=Counter(r['label'] for r in train);val_counts=Counter(r['label'] for r in val);test_counts=Counter(r['label'] for r in test)
    class_rows=[{'label_id':i,'label':label,'osv_train':train_counts[label],'osv_val':val_counts[label],
                 'osv_test':test_counts[label],'original_unique_images':support[i]['unique_images']} for i,label in enumerate(labels)]
    save_csv(args.output/'country_counts.csv',class_rows,list(class_rows[0]))
    atomic_json(args.output/'complete.json',{'plan':plan,'split_counts':{'train':len(train),'val':len(val),'test':len(test)},
        'sha256':{name:file_sha256(args.output/name) for name in ['manifest.csv','test.csv','labels.json','country_counts.csv']},
        'train_supported_labels':len(train_counts),'val_supported_labels':len(val_counts),'test_supported_labels':len(test_counts),
        'test_labels_without_osv_train':[label for label in labels if test_counts[label] and not train_counts[label]],
        'train_missing_labels':[label for label in labels if not train_counts[label]],'split_audit':audit,
        'original_train_replay_images':0,'test_used_for_model_selection':False})


if __name__=='__main__':main()
