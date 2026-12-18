"""Predeclared 3-seed gated-fusion ablations on one allocated GPU."""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from geobaseline.evaluation import export_report
from geobaseline.io import load_prepared, file_sha256, save_csv
from geobaseline.runtime import seed_everything
from .cache import load_cache_metadata
from .residual import (load_country_baseline, RESIDUAL_VERSION, BASELINE_TEST_TOP1,
                       BASELINE_TEST_F1, BASELINE_VAL_F1)
from .residual_cache import build_global_cache, atomic_json
from .residual_data import ResidualDataset
from .residual_train import (source_fingerprint, make_loader, evaluate, train_variant, test_variant)

DEFAULT_CONFIG = {'epochs':30,'head_only_epochs':2,'patience':5,'batch_size':64,
                  'num_workers':4,'crop_size':160,'lr_head':5e-4,'lr_crop':1e-5,
                  'weight_decay':1e-4,'amp':True,'gradient_clip':1.,'gate_bias':-1.5,
                  'max_delta':2.,'branch_dropout':.1,'correction_l2':.001,'deterministic':True}
VARIANTS = [
    {'name':'sign_gate','use_signs':True,'use_road':False,'gate_mode':'adaptive'},
    {'name':'road_gate','use_signs':False,'use_road':True,'gate_mode':'adaptive'},
    {'name':'both_fixed','use_signs':True,'use_road':True,'gate_mode':'fixed'},
    {'name':'both_gate','use_signs':True,'use_road':True,'gate_mode':'adaptive'}]


def baseline_reports(*, output, global_cache, baseline, labels, support, rows, data_root,
                     features, config, device, smoke):
    reports = {}
    for split in ['val','test']:
        rr = [r for r in rows if r['split']==split]
        data = ResidualDataset(data_root,rr,features,global_cache,False,False,config['crop_size'])
        loader = make_loader(data,config['batch_size'],config['num_workers'],device)
        metrics,per_class,cm,predictions = evaluate(None,loader,device,labels,support,config['amp'])
        metrics.update({'split':split,'checkpoint_epoch':14,'variant':'baseline_frozen',
                        'smoke_run':smoke,'partial_evaluation':smoke,
                        'manifest_sha256':baseline['manifest_sha256']})
        export_report(Path(output)/'baseline_reference'/split,metrics,per_class,cm,predictions,rr,labels,plots=not smoke)
        reports[split] = metrics
    if not smoke:
        # Hardware/FP16 tie differences are allowed, but a wrong baseline must
        # fail before any residual experiment is trained.
        if (abs(reports['test']['top1_accuracy']-BASELINE_TEST_TOP1)>.001
                or abs(reports['test']['macro_f1_supported']-BASELINE_TEST_F1)>.002
                or abs(reports['val']['macro_f1_supported']-BASELINE_VAL_F1)>.002):
            raise ValueError('Baseline failed reproduction of the original reference; residual training aborted')
    atomic_json(Path(output)/'baseline_reproduction.json',{
        'passed':True,'smoke_run':smoke,'original_test_top1':BASELINE_TEST_TOP1,
        'current_test_top1':reports['test']['top1_accuracy'],
        'test_top1_tolerance':.001,'test_macro_f1_tolerance':.002,
        'note':'Reference evaluation verifies identity; no hyperparameters are tuned on these test scores.'})
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['baseline','data-root','prepared','features','output','config']:
        parser.add_argument('--'+name,required=True)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--detector',help='Matching detector for a final full-system raw-image demo')
    parser.add_argument('--smoke',action='store_true',help='Small marked integration check; never a full experiment')
    args = parser.parse_args()
    torch.set_num_threads(2)
    config = DEFAULT_CONFIG.copy()
    supplied = json.loads(Path(args.config).read_text())
    seeds = supplied.pop('seeds',[406,407,408])
    if set(supplied)-set(config):
        raise ValueError('Unknown residual config keys: '+str(set(supplied)-set(config)))
    config.update(supplied)
    for key in ['epochs','patience','batch_size','crop_size']:
        if not isinstance(config[key],int) or config[key]<1:
            raise ValueError('Invalid config: '+key)
    if config['crop_size']<32 or config['head_only_epochs']<0 or config['num_workers']<0:
        raise ValueError('Invalid crop size, warm-up or worker count')
    if (len(set(seeds))!=len(seeds) or not seeds or any(not isinstance(s,int) for s in seeds)
            or not 0<=config['branch_dropout']<1 or config['max_delta']<=0
            or config['correction_l2']<0):
        raise ValueError('Invalid seeds or residual regularization')
    device = torch.device(args.device)
    if device.type=='cuda' and not torch.cuda.is_available():
        raise RuntimeError('Run this suite inside an allocated Slurm GPU job')
    seed_everything(406,config['deterministic'])
    labels,rows,support,summary = load_prepared(args.prepared)
    baseline, signature = load_country_baseline(args.baseline,labels,summary)
    cue_metadata = load_cache_metadata(args.features,summary)
    if args.smoke:
        with np.load(args.features,allow_pickle=False) as d:
            ids = {p:i for i,p in enumerate(d['paths'].tolist())}
            scores = d['scores']
        sampled = []
        for split in ['train','val','test']:
            available = [r for r in rows if r['split']==split]
            signs = [r for r in available if scores[ids[r['relative_path']]].max()>0]
            chosen = signs[:4]+[r for r in available if scores[ids[r['relative_path']]].max()==0][:4]
            sampled.extend(chosen)
        rows = sampled
        config.update(epochs=1,patience=1,batch_size=4,num_workers=0,head_only_epochs=0)
        seeds = [406]
    output = Path(args.output)
    output.mkdir(parents=True,exist_ok=True)
    plan = {'version':RESIDUAL_VERSION,'baseline_sha256':file_sha256(args.baseline),
            'baseline_signature':signature,'manifest_sha256':summary['manifest_sha256'],
            'cue_cache_fingerprint':cue_metadata['fingerprint'],'config':config,'seeds':seeds,
            'variants':VARIANTS,'smoke_run':args.smoke,'implementation_sha256':source_fingerprint(),
            'policy':'Frozen baseline; epoch-0 fallback; validation Macro-F1 selection; all predeclared tests after all training.',
            'fixed_gate_control':'Constant sigmoid(-1.5), matching the initial adaptive gate; same attention and residual heads.',
            'global_augmentation':'None: deterministic frozen baseline outputs cached once. Crop brightness/contrast jitter 0.1 for training.'}
    plan_path = output/'experiment_plan.json'
    if plan_path.exists() and json.loads(plan_path.read_text())!=plan:
        raise ValueError('Experiment plan changed; create a new suite directory')
    if not plan_path.exists() and any(output.iterdir()):
        # A batch script may place only its advisory lock in this new folder.
        if any(p.name not in {'.suite.lock','environment-freeze.txt'} for p in output.iterdir()):
            raise ValueError('Refusing to reuse a nonempty suite directory')
    atomic_json(plan_path,plan)
    if (output/'complete.json').exists():
        print(json.dumps({'stage':'suite_already_complete','output':str(output)}),flush=True)
        return
    atomic_json(output/'environment.json',{'python':platform.python_version(),'torch':str(torch.__version__),
                'gpu':torch.cuda.get_device_name(device) if device.type=='cuda' else str(device),
                'baseline_signature':signature,'baseline_checkpoint_epoch':14,'smoke_run':args.smoke})
    atomic_json(output/'status.json',{'stage':'global_cache','smoke_run':args.smoke})
    cache_dir = output/'global_cache'
    cache_metadata = build_global_cache(args.baseline,args.data_root,args.prepared,labels,rows,summary,
                                       cache_dir,device,config['batch_size'],config['num_workers'],args.smoke)
    reference = baseline_reports(output=output,global_cache=cache_dir,baseline=baseline,
                                labels=labels,support=support,rows=rows,data_root=args.data_root,
                                features=args.features,config=config,device=device,smoke=args.smoke)
    validations = []
    # Tests of residual models are deferred until every predeclared training run
    # and the validation-only model selection have finished.
    for variant in VARIANTS:
        for seed in seeds:
            directory = output/variant['name']/f'seed_{seed}'
            atomic_json(output/'status.json',{'stage':'training','variant':variant['name'],'seed':seed,
                        'completed_training_runs':len(validations),'total_training_runs':len(VARIANTS)*len(seeds)})
            metrics = train_variant(baseline=baseline,baseline_signature=signature,labels=labels,support=support,
                rows=rows,data_root=args.data_root,features=args.features,global_cache=cache_dir,
                cache_metadata=cache_metadata,cue_metadata=cue_metadata,variant=variant,seed=seed,config=config,
                baseline_val=reference['val'],output=directory,device=device,smoke=args.smoke)
            validations.append({'variant':variant['name'],'seed':seed,'directory':str(directory),
                                'val_macro_f1':metrics['macro_f1_supported'],'val_top1':metrics['top1_accuracy'],
                                'checkpoint_epoch':metrics['checkpoint_epoch'],
                                'baseline_candidate_selected':metrics['baseline_candidate_selected']})
            save_csv(output/'validation_summary.csv',validations,list(validations[0]))
    winner = max(validations,key=lambda x:(x['val_macro_f1'],x['val_top1']))
    full_winner = max([r for r in validations if r['variant']=='both_gate'],
                      key=lambda x:(x['val_macro_f1'],x['val_top1']))
    atomic_json(output/'selected_by_validation.json',{'criterion':'validation Macro-F1, Top-1 tie-break',
                'selected':winner,'test_not_used_for_selection':True,
                'reporting':'Report all seeds and mean/std; the selected seed is only a deployment candidate.'})
    atomic_json(output/'selected_full_fusion_by_validation.json',{
                'criterion':'validation Macro-F1 among the three full adaptive-gate seeds',
                'selected':full_winner,'test_not_used_for_selection':True})
    tests = []
    for i,row in enumerate(validations):
        atomic_json(output/'status.json',{'stage':'test','variant':row['variant'],'seed':row['seed'],
                                         'completed_tests':i,'total_tests':len(validations)})
        metrics = test_variant(output=row['directory'],baseline=baseline,labels=labels,support=support,
                rows=rows,data_root=args.data_root,features=args.features,global_cache=cache_dir,
                device=device,config=config,smoke=args.smoke)
        tests.append({'variant':row['variant'],'seed':row['seed'],'checkpoint_epoch':metrics['checkpoint_epoch'],
            'baseline_candidate_selected':metrics['baseline_candidate_selected'],
            **{k:metrics[k] for k in ['top1_accuracy','top3_accuracy','top5_accuracy','macro_f1_supported','weighted_f1','unweighted_nll']}})
        save_csv(output/'test_summary.csv',tests,list(tests[0]))
    aggregates = []
    for variant in VARIANTS:
        group = [row for row in tests if row['variant']==variant['name']]
        aggregate = {'variant':variant['name'],'seeds':len(group)}
        for key in ['top1_accuracy','top3_accuracy','top5_accuracy','macro_f1_supported','weighted_f1','unweighted_nll']:
            values = [r[key] for r in group]
            aggregate[key+'_mean'] = float(np.mean(values))
            aggregate[key+'_std'] = float(np.std(values,ddof=1)) if len(values)>1 else 0.
        aggregates.append(aggregate)
    save_csv(output/'test_mean_std.csv',aggregates,list(aggregates[0]))
    if args.detector and not args.smoke:
        from .residual_predict import predict
        demo = next(r for r in rows if r['split']=='test' and r['label']=='Vietnam')
        predict(Path(args.data_root)/demo['relative_path'],Path(full_winner['directory'])/'best.pt',
                args.detector,output/'demo',str(device))
    complete = {'stage':'complete','training_runs':len(validations),'tests':len(tests),
                'smoke_run':args.smoke,'baseline_signature':signature,'baseline_unchanged_all_runs':True,
                'selected_by_validation':winner,'test_mean_std':aggregates}
    complete['selected_full_fusion_by_validation'] = full_winner
    atomic_json(output/'complete.json',complete)
    atomic_json(output/'status.json',complete)
    print(json.dumps(complete),flush=True)


if __name__=='__main__':
    main()
