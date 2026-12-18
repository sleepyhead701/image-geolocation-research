"""Country-label adapters for released GeoCLIP and PLONK GPS models.

Adapters are explicitly different from the papers' kilometre-threshold metrics.
No GeoGuessr train, validation or GPS labels are fitted by these adapters.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch
from geobaseline.io import file_sha256,load_json,save_csv
from geobaseline.preprocessing import mask_interface
from .cache import canonical_hash
from .external_osv5m import ISO_LABEL
from .foundation_cache import RawImages
from .geobench_metrics import ranked_metrics
from .geobench_train import verify_split,MANIFEST
from .geobench_vlm import prefetch,read_journal
from .residual_cache import atomic_json


class CountryMapper:
    def __init__(self,geojson,labels,expected_sha):
        from shapely.geometry import shape
        from shapely.strtree import STRtree
        if file_sha256(geojson)!=expected_sha:raise ValueError('Country geometry changed')
        features=load_json(geojson)['features'];self.labels=labels
        index={label:i for i,label in enumerate(labels)}
        self.geometries=[shape(f['geometry']) for f in features]
        self.ids=np.array([index.get(ISO_LABEL.get(f['properties']['ISO_A2_EH']),-1)
                           for f in features])
        self.tree=STRtree(self.geometries)

    def __call__(self,latlon):
        from shapely import points
        latlon=np.asarray(latlon)
        out=np.full(len(latlon),-1,dtype=np.int64)
        valid=np.isfinite(latlon).all(1)&(np.abs(latlon[:,0])<=90)&(np.abs(latlon[:,1])<=180)
        positions=np.flatnonzero(valid)
        hits=self.tree.query(points(latlon[valid,1],latlon[valid,0]),predicate='intersects')
        # Nested or overlapping polygons: take the smallest map unit, consistently.
        for local in np.unique(hits[0]):
            geometries=hits[1,hits[0]==local]
            picked=min(geometries,key=lambda i:(self.geometries[i].area,int(i)))
            out[positions[local]]=self.ids[picked]
        return out


def prepare(spec,official,weights):
    if not official.exists():
        subprocess.run(['git','clone','--filter=blob:none','--no-checkout',
            'https://github.com/'+spec['official_repo']+'.git',str(official)],check=True)
        subprocess.run(['git','-C',str(official),'checkout','--detach',spec['official_revision']],check=True)
    actual=subprocess.check_output(['git','-C',str(official),'rev-parse','HEAD'],text=True).strip()
    if actual!=spec['official_revision']:raise ValueError('Official source revision differs')
    prefetch(spec['weights'],weights)
    sources={p.relative_to(official).as_posix():file_sha256(p) for p in official.rglob('*')
             if p.is_file() and '.git' not in p.parts and '__pycache__' not in p.parts
             and p.suffix in ('.py','.pth','.csv')}
    marker=official/'benchmark_verified_sources.json'
    if marker.exists() and load_json(marker)!=sources:raise ValueError('Official source or weights changed')
    atomic_json(marker,sources)


def create_geoclip(spec,official,weights,mapper):
    sys.path.insert(0,str(official))
    from geoclip import GeoCLIP
    model=GeoCLIP(clip_path=str(weights)).eval().requires_grad_(False).cuda()
    gallery=model.gps_gallery.detach().cpu().numpy()
    country_ids=mapper(gallery)
    gallery_features=[]
    with torch.inference_mode():
        for batch in model.gps_gallery.split(2048):
            gallery_features.append(torch.nn.functional.normalize(model.location_encoder(batch),dim=1))
    gps_features=torch.cat(gallery_features)
    ids=torch.tensor(country_ids,device='cuda')

    @torch.inference_mode()
    def predict(image,index):
        pixels=model.image_encoder.preprocess_image(image).cuda()
        feature=torch.nn.functional.normalize(model.image_encoder(pixels),dim=1)
        values=(model.logit_scale.exp()*feature@gps_features.T)[0]
        scores=torch.full((len(mapper.labels),),-float('inf'),device='cuda')
        valid=ids>=0
        scores.scatter_reduce_(0,ids[valid],values[valid],reduce='amax',include_self=True)
        rank=scores.topk(5).indices
        top=[int(i) if torch.isfinite(scores[i]) else -1 for i in rank]
        return top,{'country_gallery_coverage':len(set(country_ids[country_ids>=0].tolist())),
                    'unknown_gallery_locations':int((country_ids<0).sum())}
    return predict


def create_plonk(spec,official,weights,mapper,streetclip):
    sys.path.insert(0,str(official))
    from plonk.models.pretrained_models import Plonk
    from plonk.models.samplers.riemannian_flow_sampler import riemannian_flow_sampler
    from plonk.models.schedulers import SigmoidScheduler
    from plonk.models.preconditioning import DDPMPrecond
    from plonk.models.postprocessing import CartesiantoGPS
    from transformers import CLIPImageProcessor,CLIPVisionModel
    model=Plonk.from_pretrained(str(weights),local_files_only=True,strict=True).cuda().eval().requires_grad_(False)
    vision,loading=CLIPVisionModel.from_pretrained(streetclip,local_files_only=True,output_loading_info=True)
    if loading.get('missing_keys') or loading.get('mismatched_keys') or loading.get('error_msgs'):
        raise ValueError('PLONK visual backbone did not fully initialize: '+str(loading))
    vision.cuda().eval().requires_grad_(False)
    processor=CLIPImageProcessor.from_pretrained(streetclip,local_files_only=True)
    scheduler=SigmoidScheduler(-7,3,1.)
    precondition=DDPMPrecond();post=CartesiantoGPS()

    @torch.inference_mode()
    def predict(image,index):
        feature=vision(**processor(images=[image],return_tensors='pt').to('cuda')).last_hidden_state[:,0]
        generator=torch.Generator(device='cuda').manual_seed(406+index)
        n=spec['gps_samples']
        batch={'y':torch.randn(n,3,device='cuda',generator=generator),'emb':feature.repeat(n,1)}
        sampled=riemannian_flow_sampler(lambda *a,**kw:precondition(model,*a,**kw),batch,
            conditioning_keys='emb',scheduler=scheduler,cfg_rate=0.,
            num_steps=80,generator=generator)
        coordinates=np.degrees(post(sampled).cpu().numpy())
        if not np.isfinite(coordinates).all():
            raise ValueError('PLONK produced non-finite GPS coordinates; do not report numerical failure as classification accuracy')
        countries=mapper(coordinates)
        counts=np.bincount(countries[countries>=0],minlength=len(mapper.labels))
        # Fixed label-index tie break; zero-mass countries are never invented.
        rank=sorted(np.flatnonzero(counts),key=lambda c:(-counts[c],int(c)))[:5]
        return (list(map(int,rank))+[-1]*5)[:5],{
            'gps_samples':n,'outside_124_or_ocean_samples':int((countries<0).sum()),
            'coordinates':coordinates.tolist()}
    return predict


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('download','evaluate'))
    for name in ('spec','official','weights','prepared','data-root','output','geometry','streetclip'):
        p.add_argument('--'+name,type=Path,required=name in ('spec','official','weights'))
    a=p.parse_args();spec=load_json(a.spec)
    if a.stage=='download':prepare(spec,a.official,a.weights);return
    if not torch.cuda.is_available():raise RuntimeError('A Slurm GPU is required')
    torch.set_num_threads(2)
    labels,rows,support,summary=verify_split(a.prepared)
    records=[r for r in rows if r['split']=='test']
    mapper=CountryMapper(a.geometry,labels,spec['geometry_sha256'])
    plan={'model':spec,'manifest_sha256':MANIFEST,'samples':len(records),'ui_mask':True,
        'source_sha256':file_sha256(__file__),
        'country_adapter':'GeoCLIP max score per country; PLONK Monte Carlo country mass',
        'coast_policy':'Exact Natural Earth map-unit containment; no nearest-country fallback'}
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'plan.json').exists() and load_json(a.output/'plan.json')!=plan:raise ValueError('GPS benchmark plan changed')
    atomic_json(a.output/'plan.json',plan)
    if (a.output/'complete.json').exists():return
    prepare(spec,a.official,a.weights)
    predict=(create_geoclip(spec,a.official,a.weights,mapper) if spec['key']=='geoclip'
             else create_plonk(spec,a.official,a.weights,mapper,a.streetclip))
    journal=a.output/'predictions.jsonl';fingerprint=canonical_hash(plan)
    found=read_journal(journal,records,fingerprint)
    images=RawImages(a.data_root,records)
    with journal.open('ab',buffering=0) as f:
        for i,row in enumerate(records):
            if i in found:continue
            top,detail=predict(mask_interface(images[i][0]),i)
            entry={'index':i,'relative_path':row['relative_path'],'image_sha256':row['sha256'],
                   'fingerprint':fingerprint,'top_ids':top,'detail':detail}
            f.write((json.dumps(entry)+'\n').encode());os.fsync(f.fileno());found[i]=entry
            if len(found)%100==0:print(json.dumps({'model':spec['key'],'completed':len(found),'total':len(records)}),flush=True)
    if set(found)!=set(range(len(records))):raise ValueError('Incomplete predictions')
    metrics,pc=ranked_metrics([int(r['label_id']) for r in records],
        [found[i]['top_ids'] for i in range(len(records))],labels,support)
    metrics.update(model=spec,manifest_sha256=MANIFEST,zero_shot=True,
        adapter_not_native_paper_metric=True,predictions_sha256=file_sha256(journal))
    save_csv(a.output/'per_class.csv',pc,list(pc[0]))
    atomic_json(a.output/'metrics.json',metrics)
    atomic_json(a.output/'complete.json',{'plan':plan,'metrics':metrics})
    print(json.dumps({'stage':'complete','model':spec['key'],'metrics':metrics}),flush=True)


if __name__=='__main__':main()
