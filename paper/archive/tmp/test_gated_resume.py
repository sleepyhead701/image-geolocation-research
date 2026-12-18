"""Exercise interruption/resume and partial test export using marked smoke data."""
from pathlib import Path
import json
import sys
sys.path.insert(0,'F:/geoguessr')
import torch
from geobaseline.io import load_prepared
from geofusion.residual import load_country_baseline
from geofusion.cache import load_cache_metadata
import geofusion.residual_train as training


def main():
    root=Path('F:/geoguessr')
    smoke=root/'artifacts/smoke_gated_v2_release'
    labels,rows,support,summary=load_prepared(root/'artifacts/baseline124')
    paths=set(json.loads((smoke/'global_cache/paths.json').read_text()))
    rows=[r for r in rows if r['relative_path'] in paths]
    baseline,signature=load_country_baseline(root/'artifacts/baseline_627/best.pt',labels,summary)
    features=root/'output/results/job_10312/HPC/data/fusion_features_v1/features.npz'
    cue=load_cache_metadata(features,summary)
    cache=json.loads((smoke/'global_cache/cache.json').read_text())
    config=json.loads((smoke/'experiment_plan.json').read_text())['config']
    config.update(epochs=2,patience=2,head_only_epochs=1)
    variant={'name':'both_gate','use_signs':True,'use_road':True,'gate_mode':'adaptive'}
    output=root/'artifacts/smoke_gated_v2_resume'
    args=dict(baseline=baseline,baseline_signature=signature,labels=labels,support=support,rows=rows,
        data_root=root/'compressed_dataset',features=features,global_cache=smoke/'global_cache',
        cache_metadata=cache,cue_metadata=cue,variant=variant,seed=406,config=config,
        baseline_val=json.loads((smoke/'baseline_reference/val/metrics.json').read_text()),
        output=output,device=torch.device('cuda:0'),smoke=True)
    original=training.save_checkpoint
    def interrupt_after_completed_epoch(path,state):
        original(path,state)
        if path.name=='last.pt' and state['epoch']==0:
            raise RuntimeError('SIMULATED_INTERRUPT_AFTER_EPOCH_1')
    training.save_checkpoint=interrupt_after_completed_epoch
    try:
        training.train_variant(**args)
        raise AssertionError('The interruption was not triggered')
    except RuntimeError as error:
        if str(error)!='SIMULATED_INTERRUPT_AFTER_EPOCH_1':raise
    finally:
        training.save_checkpoint=original
    saved=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
    assert saved['epoch']==0 and len(saved['history'])==1
    del saved
    training.train_variant(**args)
    saved=torch.load(output/'last.pt',map_location='cpu',weights_only=True)
    assert saved['epoch']==1 and len(saved['history'])==2
    assert [h['epoch'] for h in saved['history']]==[1,2]
    assert saved['baseline_signature']==signature
    assert saved['scheduler']['last_epoch']==2
    steps=sorted(set(int(v['step'].item()) for v in saved['optimizer']['state'].values()))
    assert max(steps)==4 and min(steps) in [1,2] and set(steps).issubset({1,2,4}),steps
    (output/'test').mkdir(exist_ok=True)
    (output/'test/metrics.json').write_text('{"partial_export":true}')
    result=training.test_variant(output=output,baseline=baseline,labels=labels,support=support,
         rows=rows,data_root=root/'compressed_dataset',features=features,global_cache=smoke/'global_cache',
         device=torch.device('cuda:0'),config=config,smoke=True)
    assert result['samples']==8 and (output/'complete.json').is_file()
    checks={'smoke_run':True,'interruption_and_resume_verified':True,'completed_epochs':[1,2],
            'scheduler_last_epoch':2,'optimizer_step_values':steps,'partial_test_export_recovered':True,
            'baseline_unchanged':True,'baseline_signature':signature}
    (root/'artifacts/gated_v2_resume_verification.json').write_text(json.dumps(checks,indent=2)+'\n')
    print(json.dumps(checks,indent=2),flush=True)


if __name__=='__main__':main()
