"""Frozen supervised probes and StreetCLIP country-text zero-shot baseline."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from statistics import mean
import torch
from torch.utils.data import DataLoader
from geobaseline.io import load_json,file_sha256,save_csv
from .foundation_backbones import MODELS,download_model
from .foundation_cache import RawImages,collate_images,cache_features
from .foundation_train import HEADS,train_head,test_head
from .geobench_train import verify_split,MANIFEST,WARMUP
from .geobench_metrics import ranked_metrics
from .residual_cache import atomic_json
from .streetclip_extensions import summarize_results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('download','evaluate'))
    p.add_argument('--encoder',choices=('siglip2','dinov2','streetclip'),required=True)
    for name in ('models-root','prepared','data-root','output'):
        p.add_argument('--'+name,type=Path,required=name=='models-root')
    a=p.parse_args();directory=download_model(a.encoder,a.models_root)
    if a.stage=='download':
        if a.encoder=='streetclip':
            from huggingface_hub import snapshot_download
            spec=MODELS['streetclip']
            snapshot_download(spec['repo'],revision=spec['revision'],local_dir=directory,
                token=False,allow_patterns=['tokenizer*','vocab.json','merges.txt',
                    'special_tokens_map.json','processor_config.json'])
        return
    if not torch.cuda.is_available():raise RuntimeError('Request a Slurm GPU')
    torch.set_num_threads(2);device=torch.device('cuda')
    labels,rows,support,summary=verify_split(a.prepared)
    a.output.mkdir(parents=True,exist_ok=True)
    if (a.output/'complete.json').exists():return
    if a.encoder=='streetclip':
        from transformers import CLIPModel,CLIPProcessor
        from geobaseline.preprocessing import mask_interface
        model=CLIPModel.from_pretrained(directory,local_files_only=True).cuda().eval().requires_grad_(False)
        processor=CLIPProcessor.from_pretrained(directory,local_files_only=True)
        captions=['A Street View photo in '+label+'.' for label in labels]
        text=processor(text=captions,return_tensors='pt',padding=True).to('cuda')
        records=[r for r in rows if r['split']=='test']
        loader=DataLoader(RawImages(a.data_root,records),batch_size=8,shuffle=False,
                          num_workers=2,collate_fn=collate_images)
        ids=[];pred=[]
        with torch.inference_mode():
            feature=model.get_text_features(**text)
            if not isinstance(feature,torch.Tensor):feature=feature.pooler_output
            feature=torch.nn.functional.normalize(feature,dim=1)
            for images,indices in loader:
                pixels=processor(images=[mask_interface(im) for im in images],return_tensors='pt')['pixel_values'].cuda()
                image=model.get_image_features(pixel_values=pixels)
                if not isinstance(image,torch.Tensor):image=image.pooler_output
                top=(torch.nn.functional.normalize(image,dim=1)@feature.T).topk(5,1).indices.cpu().tolist()
                ids.extend(top)
                pred.extend({'relative_path':records[i]['relative_path'],'image_sha256':records[i]['sha256'],
                    'top_ids':json.dumps(rank)} for i,rank in zip(indices,top))
        m,pc=ranked_metrics([int(r['label_id']) for r in records],ids,labels,support)
        m.update(manifest_sha256=MANIFEST,model=MODELS['streetclip'],zero_shot=True,
                 prompt_template='A Street View photo in {label}.',native_center_crop=True)
        save_csv(a.output/'predictions.csv',pred,list(pred[0]));save_csv(a.output/'per_class.csv',pc,list(pc[0]))
        atomic_json(a.output/'metrics.json',m)
        atomic_json(a.output/'complete.json',{'metrics':m});return
    cache=a.output/'features'
    meta=cache_features(a.encoder,directory,a.data_root,rows,summary,cache,device,batch_size=16,workers=2)
    heads=[h for h in HEADS if h['name'] in ('linear_ce','cosine_la_tau05')]
    validation={h['name']:[] for h in heads}
    for head in heads:
        for seed in (406,407,408):
            m=train_head(encoder=a.encoder,head=head,seed=seed,config=WARMUP,
                cache=cache,cache_meta=meta,labels=labels,rows=rows,support=support,
                summary=summary,output=a.output/head['name']/f'seed_{seed}',device=device)
            validation[head['name']].append(m)
    chosen=max(validation,key=lambda key:(mean(m['macro_f1_supported'] for m in validation[key]),
        mean(m['top1_accuracy'] for m in validation[key]),key))
    atomic_json(a.output/'selection_sealed_before_test.json',{'head':chosen,
        'rule':'Mean validation Macro-F1 over three seeds; Top-1 as tie break',
        'validation':validation,'manifest_sha256':MANIFEST})
    results=[test_head(directory=a.output/chosen/f'seed_{s}',cache=cache,labels=labels,
        rows=rows,support=support,device=device) for s in (406,407,408)]
    result=summarize_results(a.encoder+' '+chosen,results)
    save_csv(a.output/'test_mean_std.csv',[result],list(result))
    atomic_json(a.output/'complete.json',{'chosen_head':chosen,'results':results,'mean_std':result,
        'manifest_sha256':MANIFEST,'supervised':True})
    print(json.dumps({'stage':'complete','encoder':a.encoder,'results':result}),flush=True)


if __name__=='__main__':main()
