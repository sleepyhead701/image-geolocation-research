"""Run frozen-checkpoint mechanisms with identical images, labels and candidates."""

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from geobaseline.io import file_sha256, load_json, read_csv, save_csv
from geobaseline.preprocessing import mask_interface
from .crop_contribution_study import paired_counts
from .crop_mechanism_encoder import encode_rendered
from .crop_mechanism_views import (ARMS, CONTRASTS, GLOBAL_CANVAS, OBJECT_ARMS, contrast_spec,
                                   native_scale_geometry, render_object_controls, render_quadrants, scale_summary)
from .discriminative_local import lme, metrics, top5
from .discriminative_local_study import atomic_json, load_split, verify_inputs
from .foundation_backbones import MODELS
from .foundation_cache import RawImages, collate_images
from .fulltrain_dense_study import load_heads, make_encoder
from .geobench_train import verify_split
from .local_evidence_data import OsvFrozenData
from .osv_adapt import MixedImages
from .streetclip_views import clip_views


SEEDS = (406,407,408)
ATTENTION_ARMS = ('small_scope_65','small_scope_85','small_scope_85_blur_context',
                  'small_scope_100','small_scope_100_blur_context')


def cohort_indices(records, limit):
    """Select by a path hash only, then restore manifest order for all arms and seeds."""
    if limit<0:
        raise ValueError('Image limit must be nonnegative')
    if not limit or limit>=len(records):
        return np.arange(len(records))
    priority = sorted(range(len(records)),key=lambda i:hashlib.sha256(
        ('crop-mechanism-v1:'+records[i]['relative_path']).encode()).digest())
    return np.array(sorted(priority[:limit]))


def read_boxes(filename):
    result = defaultdict(list)
    if filename is not None:
        seen = set()
        for row in read_csv(filename):
            key = (row['relative_path'],row['object_id'])
            box = tuple(float(row[k]) for k in ('x0','y0','x1','y1'))
            x0,y0,x1,y1 = box
            if key in seen or not (0<=x0<x1<=1 and 0<=y0<y1<=1):
                raise ValueError(f'Duplicate or invalid normalized box: {key}')
            seen.add(key)
            result[key[0]].append((key[1],box))
    return result


def geometry_rows(paths, images, boxes):
    geometry, objects = [], []
    for path,image in zip(paths,images):
        for tile in range(4):
            g = native_scale_geometry(image.size,tile)
            geometry.append({'relative_path':path,'tile':tile,**g})
            for object_id, coords in boxes.get(path,[]):
                box = tuple(v*image.size[i%2] for i,v in enumerate(coords))
                obj = native_scale_geometry(image.size,tile,box)
                objects.append({'relative_path':path,'object_id':object_id,'tile':tile,**obj})
    return geometry, objects


def frozen_geo(config, seed, split, labels, rows, device):
    data = load_split(config,seed,split,labels,rows)
    source = Path(config['base_run'])
    _, head, state = load_heads(source,seed,labels,device)
    expected = MODELS['streetclip']
    directory = Path(config['models_root'])/('streetclip_'+expected['revision'][:12])
    if not directory.is_dir():
        raise ValueError(f'Pinned StreetCLIP checkpoint directory missing: {directory}')
    native = load_json(directory/'verified_weights.json')
    required = {'config.json','preprocessor_config.json',expected['weights']}
    if native['spec']!=expected or set(native['sha256'])!=required or any(
            file_sha256(directory/name)!=sha for name,sha in native['sha256'].items()):
        raise ValueError('Native StreetCLIP file differs from the pinned manifest')
    model, processor = make_encoder(config,state,directory,device)
    return model, processor, head, data


def frozen_osv(provider, seed, split, device):
    model, processor = provider.load_encoder(seed,device)
    head, local = provider.heads(seed)
    path = provider.base/f'seed_{seed}/selected_by_validation.json'
    records = provider.test if split=='test' else [row for row in provider.rows if row['split']=='val']
    data = {'records':records,'y':np.array([int(r['label_id']) for r in records]),
            'base_lambda':load_json(path)['local']['weight'],'base_beta':0.}
    return model, processor, local.to(device), head.to(device), data


def paired_delta(before, after, y, counts):
    top1 = paired_counts(before[:,0]==y, after[:,0]==y)
    old = metrics(before,y,counts)
    new = metrics(after,y,counts)
    return {'top1_paired':top1, 'delta_macro_f1':new['macro_f1_supported']-old['macro_f1_supported'],
            'delta_top5':new['top5_accuracy']-old['top5_accuracy']}


def analyze(scores, candidates, y, counts):
    ranked = {name:top5(s,candidates)[0] for name,s in scores.items()}
    report = {name:metrics(ids,y,counts) for name,ids in ranked.items()}
    against_context = {name:paired_delta(ranked[base],ranked[arm],y,counts)
                       for name,(arm,base) in CONTRASTS.items() if arm in ranked and base in ranked}
    interaction = ('large_scope_85','large_scope_65','small_scope_85','small_scope_65')
    if all(name in report for name in interaction):
        a,b,c,d = [report[name] for name in interaction]
        against_context['scale_x_scope_interaction_85_vs_65'] = {metric:a[metric]-b[metric]-c[metric]+d[metric]
          for metric in ('top1_accuracy','macro_f1_supported','top5_accuracy')}
    return report, ranked, against_context


def paired_cluster_bootstrap(out, runs, draws=1500):
    """Resample spatial/visual groups where recorded, sharing each resample across seeds."""
    result = {}
    for split in ('val','test'):
        group = [run for run in runs if run['split']==split]
        if not group:
            continue
        records, reference_y, correct = None, None, defaultdict(list)
        for run in group:
            source = out/split/f"seed_{run['seed']}"
            manifest = load_json(source/'manifest_order.json')
            with np.load(source/'predictions.npz') as data:
                y = data['y']
                if records is None:
                    records,reference_y = manifest,y
                if manifest!=records or not np.array_equal(reference_y,y):
                    raise ValueError('Paired resampling requires the same records and labels in every seed')
                for name in run['metrics']:
                    correct[name].append(data[f'top5_{name}'][:,0]==y)
        keys = tuple(CONTRASTS) + ('native_e2_vs_matching_base_no_local',)
        comparisons = dict(CONTRASTS,native_e2_vs_matching_base_no_local=('native_e2','matching_base_no_local'))
        _, groups = np.unique(records['groups'],return_inverse=True)
        size = np.bincount(groups)
        if len(size)<2:
            continue
        result[split] = {}
        for key in keys:
            target, source = comparisons[key]
            if target not in correct or source not in correct:
                continue
            change = np.stack(correct[target]).mean(0)-np.stack(correct[source]).mean(0)
            sums = np.bincount(groups,weights=change)
            rng = np.random.default_rng(3014)
            resamples = []
            for start in range(0,draws,64):
                pick = rng.integers(len(size),size=(min(64,draws-start),len(size)))
                resamples.extend(sums[pick].sum(1)/size[pick].sum(1))
            result[split][key] = {'mean_top1_change':float(change.mean()),
                'percentile_ci95':np.quantile(resamples,[.025,.975]).tolist(),
                'images':len(change),'groups':len(size),'draws':draws,
                'group_unit':'group_id if supplied by manifest; image otherwise',
                'pointwise_intervals':True}
    return result


def native_replay(actual, cached):
    difference = np.abs(actual-cached)
    return {'max_raw_logit_abs_error':float(difference.max()),'mean_raw_logit_abs_error':float(difference.mean()),
            'fraction_tile_predictions_changed':float((actual.argmax(2)!=cached.argmax(2)).mean())}


@torch.inference_mode()
def evaluate_split(args, seed, split, kind, labels, rows, counts, boxes, out, device):
    if args.dataset=='geo':
        model, processor, local, data = frozen_geo(kind,seed,split,labels,rows,device)
        head = None
        image_root = Path(kind['root'])/'data/compressed_dataset'
        dataset_class = RawImages
    else:
        model, processor, local, head, data = frozen_osv(kind,seed,split,device)
        image_root = kind.base/'input_bridge'
        dataset_class = MixedImages
    patch = int(model.vision_model.config.patch_size)
    if patch!=14:
        raise ValueError('This study is specified for the 14-pixel patch grid')
    fill = tuple(round(255*v) for v in processor.image_mean)
    wanted = cohort_indices(data['records'],args.val_limit if split=='val' else args.test_limit)
    selected = [data['records'][i] for i in wanted]
    labels_true = data['y'][wanted]
    loader = DataLoader(dataset_class(image_root,selected),batch_size=args.image_batch,num_workers=args.workers,
                        shuffle=False,collate_fn=collate_images)
    boot_rng = np.random.default_rng(3851)
    attention_indices = set(cohort_indices(selected,args.attention_images)) if args.attention_images else set()
    pool_parts, series = [], defaultdict(list)
    cost = defaultdict(lambda:{'encoder_seconds':0.,'encoder_views':0,'render_seconds':0.,'tokens':0,
                              'input_tokens':0,'accessible_tokens':0,'attention_pair_proxy':0,'view_batches':0})
    diagnostic, geometry, objects, replay, object_audit = [], [], [], [], []
    token_check = {'max_score_abs_diff':0.,'argmax_mismatches':0,'rows':0}
    check_token_pair = all(name in args.arms for name in ('small_scope_65_mask_padding','small_scope_65_prune_padding'))

    for step,(images,indices) in enumerate(loader):
        masked = [mask_interface(im) for im in images]
        originals = wanted[indices]
        paths = [selected[i]['relative_path'] for i in indices]
        if seed==args.seeds[0]:
            gg,oo = geometry_rows(paths,images,boxes);geometry.extend(gg);objects.extend(oo)
        if args.dataset=='geo':
            pool = data['candidates'][originals]
            g = data['global'][originals]
            # Hold dense branch identical, including the saved arithmetic of the frozen baseline.
            fixed = data['baseline'][originals]-data['base_lambda']*data['old_lme'][originals]
        else:
            z = head(clip_views(masked,model,processor,device,GLOBAL_CANVAS)).cpu().numpy()
            pool = np.argsort(-z,axis=1,kind='stable')[:,:10]
            fixed = g = np.take_along_axis(z,pool,axis=1).astype(np.float64)
        series['global_only'].append(g)
        series['matching_base_no_local'].append(fixed)
        pool_parts.append(pool)
        order = list(args.arms)
        # Interleave arms on the same scene batch, rather than timing one entire arm in isolation.
        boot_rng.shuffle(order)
        block = {}
        annotated = {}
        if any(name in args.arms for name in OBJECT_ARMS):
            for j,(path, im) in enumerate(zip(paths,masked)):
                core_views = render_quadrants(im,ARMS['small_scope_65'],fill,patch)
                interventions, where = render_object_controls(im,core_views,boxes.get(path,[]),patch)
                annotated[j] = interventions
                object_audit.extend({'relative_path':path,**row} for row in where)
        for arm_name in order:
            arm = ARMS[arm_name]
            begin = perf_counter()
            if arm_name in OBJECT_ARMS:
                views = list(itertools.chain.from_iterable(annotated[j][arm_name] for j in range(len(masked))))
            else:
                views = list(itertools.chain.from_iterable(render_quadrants(im,arm,fill,patch) for im in masked))
            render_seconds = perf_counter()-begin
            if step==0 and check_token_pair and arm.token_mode=='mask_padding':
                check_views = views[:min(2,args.view_batch)]
                em,_,_ = encode_rendered(model,processor,check_views,device,'mask_padding',measure=False,amp=False)
                ep,_,_ = encode_rendered(model,processor,check_views,device,'prune_padding',measure=False,amp=False)
                error = float((em-ep).abs().max())
                token_check['fp32_preflight_embedding_max_abs_diff'] = error
                if error>5e-4:
                    raise ValueError(f'Mask and pruning interventions disagree in FP32: {error}')
            pieces = []
            for start in range(0,len(views),args.view_batch):
                window = views[start:start+args.view_batch]
                # Discard first-scene-batch timings as a warm-up whenever there is another batch.
                timed = step!=0 or len(loader)==1
                embedding,timing,_ = encode_rendered(model,processor,window,device,arm.token_mode)
                pieces.append(local(embedding).cpu().numpy())
                if timed:
                    item = cost[arm_name]
                    item['encoder_seconds'] += timing['seconds_excluding_preprocess']
                    item['encoder_views'] += len(window)
                    item['tokens'] += sum(timing['transformer_tokens'])
                    item['input_tokens'] += timing['input_tokens']*len(window)
                    item['accessible_tokens'] += sum(timing['accessible_tokens'])
                    item['attention_pair_proxy'] += timing['attention_pair_proxy']
                    item['view_batches'] += 1
            if step!=0 or len(loader)==1:
                cost[arm_name]['render_seconds'] += render_seconds
            logits = np.concatenate(pieces).reshape(len(images),4,len(labels))
            raw = np.take_along_axis(logits,pool[:,None,:],axis=2).astype(np.float64)
            value = fixed+data['base_lambda']*lme(raw)
            if arm_name=='native_e2' and args.dataset=='geo':
                audit = native_replay(raw,data['logits'][originals])
                if audit['max_raw_logit_abs_error']>args.replay_logit_tolerance:
                    raise ValueError(f'Native crop logits do not reproduce the frozen run: {audit}')
                replay.append(audit)
            block[arm_name] = value
            series[arm_name].append(value)
            if arm_name in ATTENTION_ARMS:
                for j,i in enumerate(indices):
                    if i not in attention_indices:
                        continue
                    for tile, view in enumerate(views[j*4:j*4+4]):
                        _,_,attention = encode_rendered(model,processor,[view],device,collect_attention=True,measure=False)
                        diagnostic.append({'relative_path':paths[j],'arm':arm_name,'tile':tile,**attention[0]})
        if all(a in block for a in ('small_scope_65_mask_padding','small_scope_65_prune_padding')):
            m,p = block['small_scope_65_mask_padding'],block['small_scope_65_prune_padding']
            token_check['max_score_abs_diff'] = max(token_check['max_score_abs_diff'],float(np.abs(m-p).max()))
            token_check['argmax_mismatches'] += int((m.argmax(1)!=p.argmax(1)).sum())
            token_check['rows'] += len(m)
        if step==0 or (step+1)%20==0 or step+1==len(loader):
            print(json.dumps({'stage':'crop_mechanism','seed':seed,'split':split,'done':indices[-1]+1,'total':len(selected)}),flush=True)

    if token_check['max_score_abs_diff']>args.replay_logit_tolerance:
        raise ValueError(f'Masked/pruned paths disagree beyond numerical tolerance: {token_check}')
    candidates = np.concatenate(pool_parts)
    all_scores = {name:np.concatenate(parts) for name,parts in series.items()}
    report,ranked,contrasts = analyze(all_scores,candidates,labels_true,counts)
    if all(name in ranked for name in (*OBJECT_ARMS,'small_scope_65')):
        eligible_paths = {row['relative_path'] for row in object_audit}
        eligible = np.array([r['relative_path'] in eligible_paths for r in selected])
        if eligible.any():
            target,background = OBJECT_ARMS
            clean = ranked['small_scope_65'][eligible]
            contrasts['annotated_object_detail_vs_clean_core'] = paired_delta(
                clean,ranked[target][eligible],labels_true[eligible],counts)
            contrasts['annotated_background_detail_vs_clean_core'] = paired_delta(
                clean,ranked[background][eligible],labels_true[eligible],counts)
            contrasts['annotated_object_vs_equal_area_background_detail'] = paired_delta(
                ranked[background][eligible],ranked[target][eligible],labels_true[eligible],counts)
        contrasts['annotated_object_eligibility'] = {'eligible_images':int(eligible.sum()),
              'evaluated_images':len(selected),'paired_treatments':len(object_audit)}
    out.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(out/'predictions.npz',candidates=candidates,y=labels_true,**{f'top5_{k}':v for k,v in ranked.items()},
                        **{f'logits_{k}':v for k,v in all_scores.items()})
    atomic_json(out/'manifest_order.json',{'paths':[r['relative_path'] for r in selected],'label_order':labels,
                                          'groups':[r.get('group_id') or r['relative_path'] for r in selected]})
    if geometry:
        save_csv(out/'native_geometry.csv',geometry,list(geometry[0]))
        ratios = np.array([r['crop_to_global_scale'] for r in geometry]).reshape(-1,4,2)
        atomic_json(out/'native_geometry_summary.json',scale_summary(ratios))
    if objects:
        save_csv(out/'native_object_boxes.csv',objects,list(objects[0]))
    if object_audit:
        save_csv(out/'object_interventions.csv',object_audit,list(object_audit[0]))
    if diagnostic:
        atomic_json(out/'attention.json',diagnostic)
    for item in cost.values():
        item['encoder_ms_per_view'] = 1000*item['encoder_seconds']/item['encoder_views']
        item['render_ms_per_view'] = 1000*item['render_seconds']/item['encoder_views']
        item['mean_tokens_per_view'] = item['tokens']/item['encoder_views']
    for name in OBJECT_ARMS:
        if name in cost:
            # Both annotated variants share the pre-render, so independent render timing is unavailable.
            cost[name]['render_seconds'] = None
            cost[name]['render_ms_per_view'] = None
    for name in ARMS:
        if name in ranked:
            contrasts[f'{name}_vs_matching_base_no_local'] = paired_delta(ranked['matching_base_no_local'],ranked[name],labels_true,counts)
    result = {'seed':seed,'split':split,'dataset':args.dataset,'images':len(selected),
              'population_images':len(data['records']),'local_coefficient':data['base_lambda'],
              'dense_coefficient':data['base_beta'],'metrics':report,'contrasts':contrasts,'cost':dict(cost),
              'native_replay':{'batches':len(replay),'max_raw_logit_abs_error':max((r['max_raw_logit_abs_error'] for r in replay),default=None)},
              'masked_pruned_equivalence':token_check,'attention_diagnostic_count':len(diagnostic),
              'cost_scope':'Measured synchronized encoder forward and token handling, excludes processor, transfer, head and image I/O; render measured separately',
              'single_batch_includes_warmup':len(loader)==1}
    return result


def seal_plan(out,plan):
    marker = out/'protocol.json'
    normalized = json.loads(json.dumps(plan))
    if marker.is_file():
        if load_json(marker)!=normalized:
            raise ValueError('Study protocol changed; choose a new isolated output directory')
    else:
        if out.exists() and any(out.iterdir()):
            raise ValueError('Refusing to mix a new study with existing output')
        atomic_json(marker,normalized)
    return file_sha256(marker)


def summarize_runs(runs):
    summary = []
    for split in ('val','test'):
        group = [row for row in runs if row['split']==split]
        if not group:
            continue
        for arm in group[0]['metrics']:
            selected = [r['metrics'][arm] for r in group]
            summary.append({'split':split,'arm':arm,'seeds':len(group),'images_per_seed':group[0]['images'],
                **{f'{key}_mean':float(np.mean([r[key] for r in selected]))
                   for key in ('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')},
                'macro_f1_sd':float(np.std([r['macro_f1_supported'] for r in selected],ddof=1)) if len(group)>1 else None})
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',choices=('geo','osv'),required=True)
    p.add_argument('--config',type=Path,required=True,help='Geo: phase-1 study.json; OSV: phase-2 deployment request or its osv object')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seeds',nargs='+',type=int,choices=SEEDS,default=list(SEEDS))
    p.add_argument('--arms',nargs='+',choices=list(ARMS))
    p.add_argument('--scope',choices=('val','test','both'),default='val')
    p.add_argument('--val-limit',type=int,default=256,help='0: full validation split')
    p.add_argument('--test-limit',type=int,default=0,help='0: full test split')
    p.add_argument('--image-batch',type=int,default=4)
    p.add_argument('--view-batch',type=int,default=4)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--attention-images',type=int,default=4,help='Label-free hash-selected images per seed and split')
    p.add_argument('--object-boxes',type=Path,help='Optional normalized original-image annotations CSV')
    p.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    p.add_argument('--replay-logit-tolerance',type=float,default=.10)
    p.add_argument('--plan-only',action='store_true')
    args = p.parse_args()
    if args.arms is None:
        args.arms = [name for name in ARMS if name not in OBJECT_ARMS or args.object_boxes]
    elif any(name in OBJECT_ARMS for name in args.arms) and not args.object_boxes:
        p.error('The object and background controls require normalized bounding boxes')
    if args.arms and any(name in OBJECT_ARMS for name in args.arms) and not all(
            name in args.arms for name in (*OBJECT_ARMS,'small_scope_65')):
        p.error('Include clean small_scope_65, object-only and matched-background arms together')
    if (len(set(args.seeds))!=len(args.seeds) or len(set(args.arms))!=len(args.arms) or
            min(args.image_batch,args.view_batch)<1 or min(args.val_limit,args.test_limit,args.attention_images,args.workers)<0 or
            not 0<args.replay_logit_tolerance<=.1):
        p.error('Check duplicate arms/seeds, batch sizes, image limits and numeric tolerance')
    args.out = args.out.resolve()
    config = load_json(args.config)
    cfg = config if args.dataset=='geo' else config.get('osv',config)
    root = Path(config.get('root',Path(cfg['base_run']).parent.parent)).resolve()
    if not args.out.is_relative_to(root/'runs'):
        p.error('Choose a new isolated output under the project runs directory')
    protected = [Path(cfg[key]).resolve() for key in ('base_run','prepared','uniform_run','candidate_run') if key in cfg]
    if any(args.out.is_relative_to(path) or path.is_relative_to(args.out) for path in protected):
        p.error('Study output overlaps a protected baseline or data path')
    plan = {'version':'crop-mechanisms-v1','settings':{k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items() if k!='plan_only'},
            'config_sha256':file_sha256(args.config),'source_sha256':{name:file_sha256(Path(__file__).with_name(name)) for name in
                ('crop_mechanism_views.py','crop_mechanism_encoder.py','crop_mechanism_study.py')},
            'object_annotations_sha256':file_sha256(args.object_boxes) if args.object_boxes else None,
            'design':contrast_spec(),'frozen_weights_heads_and_fusion':True,'no_selection_on_test':True,
            'sampling':'SHA256(path) priority independent of label/model score; same images in every condition',
            'scope_limit':'Fixed native GeoGuessr/OSV-legacy preprocessing; transfer metrics refer to each dataset-specific frozen checkpoint'}
    if args.plan_only:
        print(json.dumps(plan,indent=2));return
    torch.set_num_threads(4)
    device = torch.device(args.device)
    if device.type=='cuda' and (not torch.cuda.is_available() or torch.cuda.device_count()!=1):
        raise ValueError('Request one visible GPU for the mechanism study')
    study_sha = seal_plan(args.out,plan)
    if args.dataset=='geo':
        kind = cfg
        labels,rows,support,_ = verify_split(Path(cfg['prepared']))
        proof = verify_inputs(cfg,labels,rows)
        counts = np.array([int(r['unique_images']) for r in support])
    else:
        kind = OsvFrozenData(cfg,args.out)
        labels,rows,counts = kind.labels,kind.rows,kind.counts
    boxes = read_boxes(args.object_boxes)
    runs = []
    for split in (('val','test') if args.scope=='both' else (args.scope,)):
        for seed in args.seeds:
            dest = args.out/split/f'seed_{seed}'
            marker = dest/'complete.json'
            if marker.exists():
                entry = load_json(marker)
                if entry.get('study_sha256')!=study_sha:
                    raise ValueError('Existing seed completion does not match the sealed study')
            else:
                entry = evaluate_split(args,seed,split,kind,labels,rows,counts,boxes,dest,device)
                entry['study_sha256'] = study_sha
                atomic_json(marker,entry)
            runs.append(entry)
    unchanged = verify_inputs(cfg,labels,rows)==proof if args.dataset=='geo' else kind.unchanged()
    if not unchanged or file_sha256(args.out/'protocol.json')!=study_sha:
        raise ValueError('Protocol or frozen source changed while running')
    summary = summarize_runs(runs)
    save_csv(args.out/'test_and_val_summary.csv',summary,list(summary[0]))
    atomic_json(args.out/'complete.json',{'completed_at':datetime.now().astimezone().isoformat(),
                'study_sha256':study_sha,'summary':summary,'split_seed_results':runs,
                'paired_group_bootstrap':paired_cluster_bootstrap(args.out,runs),'frozen_sources_unchanged':True,
                'runtime':{'torch':str(torch.__version__), 'cuda':torch.version.cuda, 'device':str(device),
                  'device_name':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'}})


if __name__=='__main__':
    main()
