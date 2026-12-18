"""Deterministic balanced OSV adaptation subset with buffered spatial holdouts."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
import heapq
import json
import math
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial import cKDTree

from geobaseline.io import file_sha256,load_json,load_prepared,read_csv,save_csv
from .external_dedup import NearIndex,fingerprint,register,screen
from .external_osv5m import ISO_LABEL,REPO,REVISION
from .osv_range_zip import RemoteZip
from .residual_cache import atomic_json


EARTH=6371008.8
RADIUS=1000.


def xyz(coords):
    radians=np.radians(np.asarray(coords,dtype='float64'))
    lat,lon=radians[...,0],radians[...,1]
    return np.stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)),axis=-1)*EARTH


def spatial_clear(query,protected,radius=RADIUS):
    if not len(query):return np.array([],dtype=bool)
    if not isinstance(protected,cKDTree) and not len(protected):return np.ones(len(query),dtype=bool)
    tree=protected if isinstance(protected,cKDTree) else cKDTree(xyz(protected))
    distance=tree.query(xyz(query),workers=1)[0]
    return distance>2*EARTH*np.sin(radius/(2*EARTH))+1e-6


def location(row):
    lat,lon=float(row['latitude']),float(row['longitude'])
    if not (-90<=lat<=90 and -180<=lon<=180):raise ValueError('Invalid GPS metadata')
    return lat,lon


def tile_role(lat,lon):
    tile=f'{math.floor(lat/.1)}:{math.floor(lon/.1)}'
    value=int.from_bytes(hashlib.sha256(('osv-spatial-406:'+tile).encode()).digest()[:8],'big')
    return tile,2 if value/2**64<.15 else 1


def priority(image_id):
    return int.from_bytes(hashlib.sha256(('balanced-osv-406:'+image_id).encode()).digest()[:8],'big')


def metadata(path):
    with path.open(encoding='utf8',newline='') as handle:
        yield from csv.DictReader(handle)


def push(heap,row,capacity):
    key=priority(row['id'])
    item=(-key,row['id'],row)
    if len(heap)<capacity:heapq.heappush(heap,item)
    elif item[:2]>heap[0][:2]:heapq.heapreplace(heap,item)


def sample_metadata(train_csv,test_csv,output,train_cap=1000,val_cap=150,expected_rows=None):
    """Assign whole geographic tiles, drop crossing sequences, then sample."""
    output.mkdir(parents=True,exist_ok=True)
    plan={'train_csv_sha256':file_sha256(train_csv),'test_csv_sha256':file_sha256(test_csv),
          'train_cap_per_country':train_cap,'val_cap_per_country':val_cap,'tile_degrees':.1,
          'val_fraction_tiles':.15,'buffer_m':RADIUS,'crossing_sequences':'drop from both',
          'source_sha256':file_sha256(Path(__file__)),'expected_metadata_rows':expected_rows}
    if (output/'sampling_complete.json').exists():
        saved=load_json(output/'sampling_complete.json')
        if saved['plan']!=plan or file_sha256(output/'candidates.csv')!=saved['sha256']:
            raise ValueError('OSV sampling specification changed')
        return read_csv(output/'candidates.csv')
    seq_roles={};count=0;country_counts=Counter();invalid=Counter()
    for row in metadata(train_csv):
        count+=1
        if row['country'].strip().upper() not in ISO_LABEL:continue
        try:lat,lon=location(row)
        except (ValueError,TypeError):invalid['missing_or_invalid_gps']+=1;continue
        _,role=tile_role(lat,lon)
        sequence=row['sequence']
        if not sequence:invalid['missing_sequence']+=1;continue
        seq_roles[sequence]=seq_roles.get(sequence,0)|role
        country_counts[row['country']]+=1
    # The production entry point verifies the full pinned CSV SHA-256. Count
    # actual CSV records here: physical line counts also include the header and
    # may include newlines inside quoted fields. An explicit count remains
    # available for callers that have independently verified one.
    if not count:raise ValueError('OSV train metadata has no image records')
    print(json.dumps({'stage':'train_metadata_records','records':count,'sha256':plan['train_csv_sha256']}),flush=True)
    if expected_rows is not None and count!=expected_rows:
        raise ValueError(f'Pinned OSV train row count differs: parsed {count}, expected {expected_rows}; header excluded')
    test=list(metadata(test_csv))
    test_sequences={r['sequence'] for r in test if r['sequence']}
    test_tree=cKDTree(xyz([location(r) for r in test]))
    heaps={};excluded=Counter();buffer=[]

    def consume(batch):
        clear=spatial_clear([location(r) for r in batch],test_tree)
        for row,valid in zip(batch,clear):
            if not valid:excluded['within_1km_official_test']+=1;continue
            lat,lon=location(row);tile,role=tile_role(lat,lon)
            label=ISO_LABEL[row['country']]
            item={'id':row['id'],'label':label,'country':row['country'],'latitude':lat,'longitude':lon,
                  'sequence':row['sequence'],'creator_username':row['creator_username'],'creator_id':row['creator_id'],
                  'tile':tile,'candidate_split':'val' if role==2 else 'train','sample_key':priority(row['id'])}
            capacity=math.ceil((val_cap if role==2 else train_cap)*1.3)
            push(heaps.setdefault((role,label),[]),item,capacity)
    for row in metadata(train_csv):
        row['country']=row['country'].strip().upper()
        if row['country'] not in ISO_LABEL:continue
        if not row['sequence'] or row['sequence'] not in seq_roles:continue
        try:location(row)
        except (ValueError,TypeError):continue
        if row['sequence'] in test_sequences:excluded['sequence_in_official_test']+=1;continue
        if seq_roles[row['sequence']]==3:excluded['sequence_crosses_train_val_tiles']+=1;continue
        buffer.append(row)
        if len(buffer)==20000:consume(buffer);buffer=[]
    if buffer:consume(buffer)
    candidates=sorted([r for heap in heaps.values() for _,_,r in heap],key=lambda r:(r['candidate_split']!='val',int(r['sample_key']),r['id']))
    if not candidates:raise ValueError('No OSV train candidates remain after spatial protections')
    save_csv(output/'candidates.csv',candidates,list(candidates[0]))
    atomic_json(output/'sampling_complete.json',{'plan':plan,'official_train_rows':count,
        'mapped_country_counts':dict(country_counts),'candidate_images':len(candidates),
        'excluded_metadata_rows':dict(excluded),'invalid_metadata_rows':dict(invalid),'sha256':file_sha256(output/'candidates.csv')})
    return candidates


def fetch_candidates(source_info,candidates,root,reuse_roots=()):
    """Read only chosen members; do not download all 246 GB of train archives."""
    root.mkdir(parents=True,exist_ok=True)
    ids={r['id'] for r in candidates}
    if len(ids)!=len(candidates):raise ValueError('Repeated candidate ID')
    source=load_json(source_info)
    if source['revision']!=REVISION:raise ValueError('Different OSV revision')
    archives=[r for r in source['files'] if r['rfilename'].startswith('images/train/')]
    def work(spec):
        url=f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/'+spec['rfilename']
        archive=RemoteZip(url,spec['size'])
        result=[]
        try:
            for image_id,entry in archive.selected(ids):
                path=root/(image_id+'.jpg')
                if path.exists():
                    data=path.read_bytes()
                    if len(data)!=entry.file_size or zlib.crc32(data)&0xffffffff!=entry.CRC:
                        raise ValueError('Previously downloaded member differs from pinned archive')
                else:
                    data=None
                    for reuse in reuse_roots:
                        previous=Path(reuse)/(image_id+'.jpg')
                        if previous.is_file():
                            cached=previous.read_bytes()
                            if len(cached)==entry.file_size and zlib.crc32(cached)&0xffffffff==entry.CRC:
                                data=cached;break
                    if data is None:data=archive.read(entry)
                    temporary=path.with_suffix('.tmp');temporary.write_bytes(data);temporary.replace(path)
                result.append({'id':image_id,'relative_path':path.name,'sha256':hashlib.sha256(data).hexdigest(),
                    'archive':spec['rfilename'],'archive_sha256':spec['lfs']['sha256'],
                    'crc32':entry.CRC,'whole_archive_sha256_verified':False})
            print(json.dumps({'stage':'selected_train_download','archive':spec['rfilename'],'selected':len(result)}),flush=True)
            return result
        finally:archive.close()
    inventory=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(work,archives):inventory.extend(result)
    if {r['id'] for r in inventory}!=ids or len(inventory)!=len(ids):
        raise ValueError('Selected OSV training image coverage incomplete')
    return {r['id']:r for r in inventory}


def audit_and_split(candidates,inventory,root,old_root,old_rows,test_root,test_rows,output,labels,
                    train_cap=1000,val_cap=150):
    indexes=[NearIndex() for _ in range(3)];byte_seen={};pixel_seen={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for folder,records,prefix in ((old_root,old_rows,'old'),(test_root,test_rows,'osvtest')):
            for start in range(0,len(records),128):
                batch=records[start:start+128]
                for row,value in zip(batch,pool.map(lambda r:fingerprint(folder,r),batch)):
                    register(value,prefix+':'+row['relative_path'],byte_seen,pixel_seen,indexes)
                if start%5120==0:print(json.dumps({'stage':'adaptation_reference_index','source':prefix,'completed':min(start+128,len(records)),'total':len(records)}),flush=True)
        clean=[];rejected=[]
        for start in range(0,len(candidates),128):
            batch=candidates[start:start+128]
            for row,value in zip(batch,pool.map(lambda r:fingerprint(root,inventory[r['id']]),batch)):
                match=screen(value,byte_seen,pixel_seen,indexes)
                if match:rejected.append({'id':row['id'],**match});continue
                clean.append({**row,**inventory[row['id']], 'width':value['width'],'height':value['height']})
                register(value,'osvtrain:'+row['id'],byte_seen,pixel_seen,indexes)
            if start%5120==0:print(json.dumps({'stage':'adaptation_photo_audit','completed':min(start+128,len(candidates)),'total':len(candidates),'excluded':len(rejected)}),flush=True)
    val=[];counts=Counter()
    for row in clean:
        if row['candidate_split']=='val' and counts[row['label']]<val_cap:
            val.append(row);counts[row['label']]+=1
    if not val:raise ValueError('No spatial validation images remain')
    val_tree=cKDTree(xyz([location(r) for r in val]))
    train_candidates=[r for r in clean if r['candidate_split']=='train']
    clear=spatial_clear([location(r) for r in train_candidates],val_tree)
    train=[];counts=Counter()
    for row,valid in zip(train_candidates,clear):
        if valid and counts[row['label']]<train_cap:
            train.append(row);counts[row['label']]+=1
    if not train:raise ValueError('No spatial training images remain')
    train_tiles={r['tile'] for r in train};val_tiles={r['tile'] for r in val}
    if train_tiles&val_tiles or {r['sequence'] for r in train}&{r['sequence'] for r in val}:
        raise ValueError('Location/sequence crosses adaptation train/val')
    rows=[]
    for split,items in [('train',train),('val',val)]:
        for row in items:
            rows.append({**row,'split':split,'label_id':labels.index(row['label']),'domain':'osv',
                         'group_id':'osv_tile_'+row['tile']})
    save_csv(output/'manifest.csv',rows,list(rows[0]))
    save_csv(output/'excluded_images.csv',rejected,['id','reason','reference','view','phash_hamming','dhash_hamming','rgb_mae','gray_correlation','contrast'])
    return rows


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('root','train-source','test-source','old-root','old-prepared','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--train-cap',type=int,default=1000)
    parser.add_argument('--val-cap',type=int,default=150)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    labels,old_rows,support,old_data=load_prepared(args.old_prepared)
    if not (args.train_source/'train_metadata_verified.json').exists():raise ValueError('Wait for metadata download')
    if file_sha256(args.train_source/'train.csv')!='e227f37faf2102d97d10a60b0c78658e896e783b53081d0ca08eb73acdd10206':
        raise ValueError('OSV train metadata checksum changed')
    plan={'source_sha256':file_sha256(Path(__file__)),'range_reader_sha256':file_sha256(Path(__file__).with_name('osv_range_zip.py')),
          'dedup_sha256':file_sha256(Path(__file__).with_name('external_dedup.py')),
          'old_manifest_sha256':old_data['manifest_sha256'],'train_cap':args.train_cap,'val_cap':args.val_cap,
          'revision':REVISION,'replay_policy':'All original TRAIN images only; appended by trainer, never original val/test'}
    if (args.output/'plan.json').exists() and load_json(args.output/'plan.json')!=plan:raise ValueError('Preparation plan changed')
    atomic_json(args.output/'plan.json',plan)
    if (args.output/'complete.json').exists():
        done=load_json(args.output/'complete.json')
        if file_sha256(args.output/'manifest.csv')!=done['manifest_sha256']:raise ValueError('Prepared manifest changed')
        return
    candidates=sample_metadata(args.train_source/'train.csv',args.test_source/'test.csv',args.output,args.train_cap,args.val_cap)
    inventory=fetch_candidates(args.train_source/'source_files.json',candidates,args.root)
    test_rows=read_csv(args.test_source/'extraction_inventory.csv')
    rows=audit_and_split(candidates,inventory,args.root,args.old_root,old_rows,args.test_source,test_rows,
                         args.output,labels,args.train_cap,args.val_cap)
    atomic_json(args.output/'labels.json',labels)
    atomic_json(args.output/'complete.json',{'plan':plan,'manifest_sha256':file_sha256(args.output/'manifest.csv'),
        'rows':len(rows),'split_counts':dict(Counter(r['split'] for r in rows)),
        'train_country_counts':dict(Counter(r['label'] for r in rows if r['split']=='train')),
        'val_country_counts':dict(Counter(r['label'] for r in rows if r['split']=='val')),
        'location_tiles_disjoint':True,'sequences_disjoint':True,'min_train_val_buffer_m':RADIUS,
        'osv_official_test_buffer_m':RADIUS,'test_metrics_used':False})


if __name__=='__main__':main()
