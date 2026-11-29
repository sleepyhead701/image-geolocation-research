"""Evaluate a sealed portable inference.pt on the fixed validation or test split."""
import argparse
import json
from pathlib import Path
from filelock import FileLock
import torch
from torch.utils.data import DataLoader
from geobaseline.io import file_sha256, load_json
from .foundation_backbones import download_model, load_encoder
from .foundation_cache import RawImages, collate_images
from .foundation_train import CountryHead
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, restore_adapters, encode_train
from .streetclip_views import encode_e2_tiles
from .streetclip_rerank import rerank, local_scores, rank_report
from geobaseline.evaluation import export_report
from .train import verify_split


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint','data-root','models-root','output'):
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--prepared',type=Path,default=Path(__file__).resolve().parents[1]/'metadata/split')
    p.add_argument('--split',choices=('val','test'),default='test')
    p.add_argument('--device',default='auto')
    p.add_argument('--batch-size',type=int,default=8)
    p.add_argument('--workers',type=int,default=4)
    a=p.parse_args()
    if a.batch_size<=0 or a.workers<0:raise ValueError('Invalid loader parameters')
    labels,rows,support,summary=verify_split(a.prepared)
    records=[r for r in rows if r['split']==a.split]
    state=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
    if (state['labels']!=labels or state['manifest_sha256']!=summary['manifest_sha256']
            or state['size']!=[672,294] or state['crop_size']!=336):
        raise ValueError('Checkpoint and protected split differ')
    plan={'checkpoint_sha256':file_sha256(a.checkpoint),'manifest_sha256':summary['manifest_sha256'],
          'split':a.split,'samples':len(records),'source_sha256':file_sha256(__file__)}
    a.output.mkdir(parents=True,exist_ok=True)
    with FileLock(str(a.output)+'.lock',timeout=0):
        if (a.output/'plan.json').exists() and load_json(a.output/'plan.json')!=plan:
            raise ValueError('Choose a separate output for another checkpoint or split')
        atomic_json(a.output/'plan.json',plan)
        if (a.output/'complete.json').exists():
            print(json.dumps(load_json(a.output/'complete.json')));return
        device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else torch.device(a.device)
        native=download_model('streetclip',a.models_root)
        if load_json(native/'verified_weights.json')!=state['native_weights']:
            raise ValueError('Official backbone differs from training')
        model,processor=load_encoder('streetclip',native,device)
        attach_lora(model,state['lora']);restore_adapters(model,state['adapters'])
        model.eval().requires_grad_(False)
        head=CountryHead(768,len(labels)).to(device);head.load_state_dict(state['head']);head.eval()
        local=CountryHead(768,len(labels)).to(device);local.load_state_dict(state['local_head']);local.eval()
        loader=DataLoader(RawImages(a.data_root,records),batch_size=a.batch_size,
                          num_workers=a.workers,shuffle=False,collate_fn=collate_images)
        all_ids=[];all_scores=[]
        with torch.inference_mode():
            for images,indices in loader:
                if indices!=list(range(len(all_ids),len(all_ids)+len(images))):
                    raise ValueError('Evaluation image order changed')
                global_logits=head(encode_train(images,model,processor,device,(672,294)))
                crops=encode_e2_tiles(images,model,processor,device)
                ids,scores=rerank(global_logits,local_scores(local,crops,'classwise'),state['lambda'])
                if not torch.equal(ids.sort(1).values,global_logits.topk(5,1).indices.sort(1).values):
                    raise ValueError('Candidate reranking changed the Top-5 set')
                all_ids.extend(ids.cpu().tolist());all_scores.extend(scores.cpu().tolist())
                if len(all_ids)%200==0:print(json.dumps({'evaluated':len(all_ids),'total':len(records)}),flush=True)
        ids=torch.tensor(all_ids);scores=torch.tensor(all_scores)
        y=torch.tensor([int(r['label_id']) for r in records])
        if len(ids)!=len(records):raise ValueError('Incomplete evaluation')
        metrics,pc,cm=rank_report(ids,y,labels,support)
        metrics.update(manifest_sha256=summary['manifest_sha256'],seed=state['seed'],split=a.split,
                       checkpoint_sha256=plan['checkpoint_sha256'],partial_evaluation=False,
                       prediction_score_type='softmax conditional on the fixed global Top-5')
        predictions=[{'index':i,'top_ids':rank,'top_scores':prob}
                     for i,(rank,prob) in enumerate(zip(ids.tolist(),scores.softmax(1).tolist()))]
        export_report(a.output,metrics,pc,cm,predictions,records,labels,plots=False)
        atomic_json(a.output/'complete.json',{'plan':plan,'metrics':metrics,
                    'predictions_sha256':file_sha256(a.output/'predictions.csv')})
    print(json.dumps(metrics))


if __name__=='__main__':
    main()
