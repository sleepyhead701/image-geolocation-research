"""Country-blind external-image screening against ALL old train/val/test images.

Raw SHA256, EXIF-oriented decoded-pixel SHA256, and verified pHash/dHash
candidates in raw, UI-masked, and scene-only views. This is a practical image
overlap audit, not a proof of geographic or undisclosed pretraining independence.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, ImageDraw

from geobaseline.io import file_sha256, load_json, load_prepared, read_csv, save_csv
from geobaseline.preprocessing import WIDE_UI, NARROW_UI, mask_interface
from .external_osv5m import REVISION, ISO_LABEL, extract_images, read_metadata
from .residual_cache import atomic_json


VIEWS = ('raw', 'masked', 'scene')
COSINE = np.cos(np.pi*(np.arange(32)+.5)[None, :]*np.arange(8)[:, None]/32).astype('float32')
COSINE[0] *= 1/np.sqrt(2)


def fingerprint(root, row):
    path = root/row['relative_path']
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if sha != row['sha256']:
        raise ValueError('Image bytes differ from inventory: '+str(path))
    with Image.open(io.BytesIO(data)) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    width, height = image.size
    pixel = hashlib.sha256(f'{width}x{height}:'.encode()+image.tobytes()).hexdigest()
    scene = image.crop((round(.05*width), round(.13*height), round(.81*width), round(.64*height)))
    mask = Image.new('L', image.size, 255)
    draw = ImageDraw.Draw(mask)
    for x0,y0,x1,y1 in WIDE_UI if width/height >= 1.8 else NARROW_UI:
        draw.rectangle((int(x0*width), int(y0*height), int(x1*width)-1, int(y1*height)-1), fill=0)
    valid = np.asarray(mask.resize((64,32), Image.Resampling.NEAREST)) > 0
    result = []
    for kind, view in zip(VIEWS, (image, mask_interface(image), scene)):
        thumb = np.asarray(view.resize((64,32), Image.Resampling.BILINEAR))
        gray32 = np.asarray(view.convert('L').resize((32,32), Image.Resampling.BILINEAR), dtype='float32')
        coefficients = (COSINE@gray32@COSINE.T).ravel()[1:]
        phash = int.from_bytes(np.packbits(coefficients > np.median(coefficients)).tobytes(), 'big')
        small = np.asarray(view.convert('L').resize((9,8), Image.Resampling.BILINEAR))
        dhash = int.from_bytes(np.packbits(small[:,1:] > small[:,:-1]).tobytes(), 'big')
        result.append((phash,dhash,thumb, valid if kind == 'masked' else np.ones((32,64), dtype=bool)))
    return {'sha256':sha,'pixel_sha256':pixel,'width':width,'height':height,'views':result}


def agreement(a, b, valid):
    aa,bb = a[valid].astype('float32'), b[valid].astype('float32')
    mae = float(np.abs(aa-bb).mean()/255)
    aa,bb = aa.mean(1), bb.mean(1)
    contrast = float(min(aa.std(),bb.std()))
    aa,bb = aa-aa.mean(),bb-bb.mean()
    denominator = float(np.linalg.norm(aa)*np.linalg.norm(bb))
    correlation = float(np.dot(aa,bb)/denominator) if denominator else 0.
    return mae,correlation,contrast


class NearIndex:
    def __init__(self):
        self.bands = [defaultdict(list) for _ in range(4)]
        self.records=[]

    def add(self, value, reference):
        phash, dhash, thumb, valid = value
        idx=len(self.records)
        # Keep lossless compact buffers, not decoded NumPy/Pillow storage, for
        # every indexed image. Decompress only after both hash gates pass.
        self.records.append((phash,dhash,zlib.compress(thumb.tobytes(),1),
                             np.packbits(valid).tobytes(),reference))
        # Texture-free images cannot be safely verified by correlation.
        if float(thumb[valid].std()) < 3:
            return
        for k,index in enumerate(self.bands):
            index[(phash>>(16*k))&65535].append(idx)

    def query(self, value):
        phash,dhash,thumb,valid = value
        candidates=set()
        for k,index in enumerate(self.bands):
            band=(phash>>(16*k))&65535
            candidates.update(index.get(band,()))
            for bit in range(16):
                candidates.update(index.get(band^(1<<bit),()))
        # Four bands guarantee a <=7-bit neighbor has one band at distance <=1.
        for i in sorted(candidates):
            op,od,compressed,packed,reference=self.records[i]
            pd,dd=(phash^op).bit_count(),(dhash^od).bit_count()
            if pd>7 or dd>10:
                continue
            ot=np.frombuffer(zlib.decompress(compressed),dtype='uint8').reshape(32,64,3)
            ov=np.unpackbits(np.frombuffer(packed,dtype='uint8'),count=32*64).reshape(32,64).astype(bool)
            scene=valid&ov
            if scene.sum()<64:
                continue
            mae,corr,contrast=agreement(thumb,ot,scene)
            if mae<=.04 and corr>=.985 and contrast>=3:
                return {'reference':reference,'phash_hamming':pd,'dhash_hamming':dd,
                        'rgb_mae':mae,'gray_correlation':corr,'contrast':contrast}
        return None


def screen(value, byte_seen, pixel_seen, indexes):
    if value['sha256'] in byte_seen:
        return {'reason':'byte_duplicate','reference':byte_seen[value['sha256']]}
    if value['pixel_sha256'] in pixel_seen:
        return {'reason':'decoded_pixel_duplicate','reference':pixel_seen[value['pixel_sha256']]}
    for kind,index,view in zip(VIEWS,indexes,value['views']):
        match=index.query(view)
        if match:
            return {'reason':'near_duplicate_candidate','view':kind,**match}
    return None


def register(value, reference, byte_seen, pixel_seen, indexes):
    byte_seen.setdefault(value['sha256'],reference)
    pixel_seen.setdefault(value['pixel_sha256'],reference)
    for index,view in zip(indexes,value['views']):
        index.add(view,reference)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('external','old-root','old-prepared','output'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    labels,old_rows,support,old_data=load_prepared(args.old_prepared)
    if set(labels)!=set(ISO_LABEL.values()) or len(labels)!=124:
        raise ValueError('Use the exact original 124-label mapping')
    download=load_json(args.external/'downloads_verified.json')
    if download['revision']!=REVISION:
        raise ValueError('Different OSV source revision')
    args.output.mkdir(parents=True,exist_ok=True)
    plan={'revision':REVISION,'old_manifest_sha256':old_data['manifest_sha256'],
          'old_labels_sha256':old_data['labels_sha256'],'source_sha256':file_sha256(Path(__file__)),
          'country_mapping_sha256':file_sha256(Path(__file__).with_name('external_osv5m.py')),
          'external_metadata_sha256':file_sha256(args.external/'test.csv'),
          'old_reference_splits':['train','val','test'],'phash_distance':7,'dhash_distance':10,
          'rgb_mae_max':.04,'gray_correlation_min':.985,'contrast_min':3,
          'views':list(VIEWS),'selection_uses_predictions_or_accuracy':False,
          'model_outputs_remain':124,'dataset_train_used':False,
          'limitations':['Geographic/panorama overlap with old data cannot be verified without old GPS.',
                        'Perceptual/geometry checks cannot prove absence of every possible transformed duplicate.',
                        'Undisclosed foundation-model pretraining data cannot be audited.']}
    if (args.output/'plan.json').exists() and load_json(args.output/'plan.json')!=plan:
        raise ValueError('External preparation protocol changed; use a new output')
    atomic_json(args.output/'plan.json',plan)
    if (args.output/'complete.json').exists():
        done=load_json(args.output/'complete.json')
        for name,sha in done['sha256'].items():
            if file_sha256(args.output/name)!=sha:
                raise ValueError('Prepared external dataset changed')
        print('External metadata already prepared and verified',flush=True)
        return
    records=read_metadata(args.external/'test.csv')
    inventory_path=args.external/'extraction_inventory.csv'
    if not inventory_path.exists():
        inventory=extract_images(args.external,records)
    else:
        inventory=read_csv(inventory_path)
    metadata={r['id']:r for r in records}
    selected=sorted(inventory,key=lambda r:r['id'])
    expected={r['id'] for r in records if r['country'].strip().upper() in ISO_LABEL}
    if {r['id'] for r in selected}!=expected or len(selected)!=len(expected):
        raise ValueError('Extraction inventory must cover all supported-country test images')
    indexes=[NearIndex() for _ in VIEWS]
    byte_seen,pixel_seen={},{}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for start in range(0,len(old_rows),256):
            batch=old_rows[start:start+256]
            values=pool.map(lambda r:fingerprint(args.old_root,r),batch)
            for row,value in zip(batch,values):
                register(value,'old:'+row['relative_path'],byte_seen,pixel_seen,indexes)
            if start%5120==0:
                print(f'Indexed old images {min(start+256,len(old_rows))}/{len(old_rows)}',flush=True)
        kept,rejected=[],[]
        label_ids={label:i for i,label in enumerate(labels)}
        for start in range(0,len(selected),256):
            batch=selected[start:start+256]
            # All source byte checks are strict. Corrupt images fail preparation
            # instead of silently changing benchmark coverage.
            values=pool.map(lambda r:fingerprint(args.external,r),batch)
            for row,value in zip(batch,values):
                source=metadata[row['id']]
                match=screen(value,byte_seen,pixel_seen,indexes)
                if match:
                    rejected.append({'id':row['id'],'country':source['country'],**match})
                    continue
                label=ISO_LABEL[source['country'].strip().upper()]
                item={'id':row['id'],'relative_path':row['relative_path'],'sha256':value['sha256'],
                      'pixel_sha256':value['pixel_sha256'],'width':value['width'],'height':value['height'],
                      'label_id':label_ids[label],'label':label,'country_iso2':source['country'],
                      'latitude':source['latitude'],'longitude':source['longitude'],
                      'sequence':source['sequence'],'captured_at':source['captured_at'],
                      'creator_username':source['creator_username'],'creator_id':source['creator_id'],
                      'split':'test','group_id':'osv_sequence_'+(source['sequence'] or row['id'])}
                kept.append(item)
                register(value,'external:'+row['id'],byte_seen,pixel_seen,indexes)
            if start%5120==0:
                print(f'Screened external {min(start+256,len(selected))}/{len(selected)}, excluded={len(rejected)}',flush=True)
    if not kept:
        raise ValueError('No external images remain')
    save_csv(args.output/'manifest.csv',kept,list(kept[0]))
    save_csv(args.output/'excluded_duplicates.csv',rejected,
             ['id','country','reason','reference','view','phash_hamming','dhash_hamming','rgb_mae','gray_correlation','contrast'])
    atomic_json(args.output/'labels.json',labels)
    save_csv(args.output/'class_support_original.csv',support,list(support[0]))
    counts=Counter(r['label'] for r in kept)
    save_csv(args.output/'country_coverage.csv',[{'label':label,'external_test_images':counts[label],
        'original_train_images':support[i]['train'],'original_unique_images':support[i]['unique_images']}
        for i,label in enumerate(labels)],['label','external_test_images','original_train_images','original_unique_images'])
    summary={'plan':plan,'original_reference_images':len(old_rows),'osv_test_images':len(records),
             'supported_images_before_dedup':len(selected),'kept_images':len(kept),
             'supported_labels':len(counts),'unsupported_images':len(records)-len(selected),
             'excluded_by_reason':dict(Counter(r['reason'] for r in rejected)),
             'country_coverage':dict(sorted(counts.items())),
             'external_root':str(args.external),'all_original_splits_screened':True,
             'further_geometric_screening_before_test_metrics':True,
             'sha256':{name:file_sha256(args.output/name) for name in
                       ['manifest.csv','labels.json','class_support_original.csv','country_coverage.csv','excluded_duplicates.csv']}}
    atomic_json(args.output/'complete.json',summary)
    print(__import__('json').dumps({k:v for k,v in summary.items() if k not in ('plan','country_coverage')}),flush=True)


if __name__=='__main__':
    main()
