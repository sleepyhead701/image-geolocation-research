"""Run the gated full system from one raw image, without a precomputed cache."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageOps,ImageDraw
import torch
from torchvision.transforms import functional as TF

from geobaseline.io import file_sha256
from geobaseline.preprocessing import mask_interface,prepare_image,MEAN,STD
from .cache import select_boxes
from .residual import ResidualGeoFusion,RESIDUAL_VERSION
from .residual_cache import atomic_json
from .residual_data import prepare_sign_inputs
from .road import extract_road,ROAD_NAMES


def predict(image_path,checkpoint_path,detector_path,output,device='cuda:0'):
    from ultralytics import YOLO
    checkpoint_path = Path(checkpoint_path)
    state = torch.load(checkpoint_path,map_location='cpu',weights_only=True)
    if state.get('residual_version')!=RESIDUAL_VERSION:
        raise ValueError('Expected a residual-fusion v2 checkpoint')
    spec,labels = state['spec'],state['labels']
    if spec['smoke_run']:
        raise ValueError('Smoke checkpoints cannot be used as completed country models')
    provenance = json.loads((checkpoint_path.parent/'features_provenance.json').read_text())
    cue = provenance['spec']
    if (provenance['fingerprint']!=spec['cue_cache_fingerprint']
            or file_sha256(detector_path)!=cue['detector_sha256']):
        raise ValueError('Inference detector differs from the training detector')
    variant,config = spec['variant'],spec['config']
    baseline = {k.removeprefix('baseline.'):v for k,v in state['model'].items() if k.startswith('baseline.')}
    model = ResidualGeoFusion(baseline,len(labels),variant['use_signs'],variant['use_road'],
                             variant['gate_mode'],pretrained_crop=False,gate_bias=config['gate_bias'],
                             max_delta=config['max_delta'],branch_dropout=config['branch_dropout'])
    model.load_state_dict(state['model'])
    model.assert_baseline_unchanged()
    if model.baseline_signature!=spec['baseline_signature']:
        raise ValueError('Baseline tensors differ from the verified country checkpoint')
    device = torch.device(device)
    model.to(device).eval()
    with Image.open(image_path) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGB')
    detector = YOLO(str(detector_path))
    result = detector.predict(mask_interface(image),device=str(device),imgsz=cue['imgsz'],
                              conf=cue['confidence'],iou=cue['iou'],max_det=50,rect=False,
                              half=False,verbose=False,save=False)[0]
    boxes,scores = select_boxes(result,image,cue['max_crops'])
    fixed_boxes = np.zeros((cue['max_crops'],4),np.float32)
    fixed_scores = np.zeros(cue['max_crops'],np.float32)
    if boxes:
        fixed_boxes[:len(boxes)] = boxes
        fixed_scores[:len(scores)] = scores
    crops,mask,quality = prepare_sign_inputs(image,fixed_boxes,fixed_scores,config['crop_size'])
    road = extract_road(image)
    scene = prepare_image(image,512,256,True)
    tensors = [TF.normalize(TF.to_tensor(scene),MEAN,STD)[None],crops[None],mask[None],
               torch.from_numpy(road)[None],torch.from_numpy(fixed_scores)[None],quality[None]]
    with torch.inference_mode(),torch.autocast(device.type,dtype=torch.float16,
                                             enabled=config['amp'] and device.type=='cuda'):
        logits,details = model(*[t.to(device) for t in tensors],return_details=True)
    values,ids = logits.float().softmax(1)[0].topk(5)
    data = {'top5':[{'label':labels[i],'score':float(v)} for i,v in zip(ids.tolist(),values.tolist())],
            'variant':variant['name'],'seed':spec['seed'],'checkpoint_epoch':state['epoch']+1,
            'sign_boxes_xyxy_normalized':boxes,'sign_confidence':scores,
            'sign_quality':quality.tolist(),'road_cues':dict(zip(ROAD_NAMES,road.tolist())),
            'gates':{name:float(value[0,0]) for name,value in details.items() if name.endswith('_gate')},
            'baseline_signature':spec['baseline_signature'],'baseline_unchanged':True,
            'note':'Softmax scores are uncalibrated; road features are heuristic candidates.'}
    output = Path(output)
    output.mkdir(parents=True,exist_ok=True)
    atomic_json(output/'prediction.json',data)
    overlay = mask_interface(image)
    draw = ImageDraw.Draw(overlay)
    for box in boxes:
        x0,y0,x1,y1 = box
        draw.rectangle((int(x0*image.width),int(y0*image.height),int(x1*image.width),int(y1*image.height)),outline='red',width=3)
    overlay.save(output/'signs_overlay.jpg')
    scene.save(output/'scene_input.jpg')
    print(json.dumps(data),flush=True)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ['image','checkpoint','detector','output']:
        parser.add_argument('--'+key,required=True)
    parser.add_argument('--device',default='cuda:0')
    args = parser.parse_args()
    predict(args.image,args.checkpoint,args.detector,args.output,args.device)


if __name__=='__main__':
    main()
