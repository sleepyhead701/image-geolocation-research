from pathlib import Path
import csv,json,numpy as np,sys
from PIL import Image,ImageOps
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
sys.path.insert(0,'F:/geoguessr')
from geofusion.road import extract_road

root=Path('F:/geoguessr'); out=root/'output/analysis/fusion_job10312_audit'
out.mkdir(parents=True,exist_ok=True)
rows=list(csv.DictReader((root/'artifacts/baseline124/manifest.csv').open(encoding='utf-8-sig',newline='')))
with np.load(root/'output/results/job_10312/HPC/data/fusion_features_v1/features.npz',allow_pickle=False) as d:
    paths={p:i for i,p in enumerate(d['paths'].tolist())};boxes=d['boxes'];scores=d['scores'];road=d['road']
rng=np.random.default_rng(406)
selected=[]
for kind,countries in [('sign',['United States','France','Germany','Japan','Brazil','Thailand']),
                       ('road',['Canada','Finland','United States','Vietnam','India','Brazil'])]:
    fig,axes=plt.subplots(3,4,figsize=(15,9.7),layout='constrained')
    for pair,country in enumerate(countries):
        candidates=[r for r in rows if r['split']=='val' and r['label']==country and
                    (scores[paths[r['relative_path']]].max()>0 if kind=='sign' else road[paths[r['relative_path']],-2]>0)]
        if not candidates:
            print('No matching validation example:',kind,country)
            for ax in axes[pair//2,(pair%2)*2:(pair%2)*2+2]: ax.axis('off')
            continue
        row=candidates[int(rng.integers(len(candidates)))];i=paths[row['relative_path']]
        with Image.open(root/'compressed_dataset'/row['relative_path']) as raw:
            image=ImageOps.exif_transpose(raw).convert('RGB')
        ax,detailax=axes[pair//2,(pair%2)*2:(pair%2)*2+2]
        ax.imshow(image);ax.set_title(country+' | validation',fontsize=10);ax.axis('off');detailax.axis('off')
        entry={'kind':kind,'relative_path':row['relative_path']}
        if kind=='sign':
            x0,y0,x1,y1=boxes[i,0]*[image.width,image.height,image.width,image.height];confidence=scores[i,0]
            ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,fill=False,color='red',lw=1.4))
            detailax.imshow(image.crop((int(x0),int(y0),int(np.ceil(x1)),int(np.ceil(y1)))))
            detailax.set_title(f'YOLO {confidence:.2f} | {x1-x0:.0f}x{y1-y0:.0f}px',fontsize=10)
            entry['confidence']=float(confidence)
        else:
            values,detail=extract_road(image,diagnostics=True)
            detailax.imshow(detail['rgb'])
            detailax.imshow(np.ma.masked_where(detail['roi']==0,detail['roi']),cmap='Blues',alpha=.16,vmin=0,vmax=255)
            for x0,y0,x1,y1 in detail['segments']: detailax.plot([x0,x1],[y0,y1],color='red',lw=.7)
            detailax.set_title(f'Heuristic flag=1 | {len(detail["segments"])} lines',fontsize=10)
            entry['segments']=len(detail['segments'])
        selected.append(entry)
    fig.suptitle('Fixed-seed predicted crops (not ground truth)' if kind=='sign' else
                 'Road candidates: blue ROI, red Hough segments (not lane ground truth)',fontsize=14)
    fig.savefig(out/f'{kind}_examples.png',dpi=130);plt.close(fig)
(out/'visual_examples.json').write_text(json.dumps(selected,indent=2),encoding='utf-8')
print('Saved diagnostic figures:',out)
