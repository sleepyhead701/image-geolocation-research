import copy
import csv
import hashlib
import json
import pytest
from geofusion.geobench_report import MANIFEST,aggregate_metrics,validate_metrics,comparative_summary,FIELDS,collect,NAMES


def example():
    return {'manifest_sha256':MANIFEST,'samples':7504,'num_output_labels':124,
        'evaluated_labels':111,'top1_accuracy':.8,'top5_accuracy':.95,'macro_f1_supported':.6,
        'cohorts_by_unique_image_count':{
            '1-19':{'samples':36,'macro_f1_supported':.3},
            '20-99':{'samples':269,'macro_f1_supported':.5}}}


def test_old_test_split_is_rejected():
    m=example();m['samples']=7502
    with pytest.raises(ValueError):validate_metrics(m)
    m=example();m['manifest_sha256']='oldsplit'
    with pytest.raises(ValueError):validate_metrics(m)


def test_missing_or_partial_result_cannot_be_published():
    m=example();m['partial_evaluation']=True
    with pytest.raises(ValueError):validate_metrics(m)
    with pytest.raises(ValueError):aggregate_metrics([example(),example()])
    m=example();m['cohorts_by_unique_image_count']['1-19']['samples']=35
    with pytest.raises(ValueError):validate_metrics(m)


def test_single_run_has_no_fabricated_seed_variance():
    result=aggregate_metrics([example()])
    assert result['macro_f1_supported']=={'mean':.6,'std':None}


def test_sample_std_and_fraction_units_are_correct():
    records=[example() for _ in range(3)]
    records[0]['macro_f1_supported']=.5;records[2]['macro_f1_supported']=.7
    result=aggregate_metrics(records)['macro_f1_supported']
    assert result['mean']==pytest.approx(.6) and result['std']==pytest.approx(.1)


def test_report_never_claims_a_win_when_the_selected_method_loses():
    records=[{'key':'ours','name':'Selected method','stats':{k:{'mean':.6,'std':.01} for k in FIELDS}}]
    records += [{'key':str(i),'name':'Qwen2.5 test '+str(i),'stats':{k:{'mean':.9,'std':None} for k in FIELDS}} for i in range(16)]
    text=comparative_summary(records)
    assert text.count('thấp hơn')==5 and text.count('xếp hạng 17')==5
    assert 'Qwen2.5' in text and 'Qwen2,5' not in text


def write_result(directory,metric):
    directory.mkdir(parents=True,exist_ok=True)
    (directory/'metrics.json').write_text(json.dumps(metric))
    with (directory/'per_class.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['label_id','label','f1'])
        writer.writeheader()
        writer.writerows({'label_id':i,'label':f'country {i}',
            'f1':metric['macro_f1_supported'] if i<111 else None} for i in range(124))


def complete_campaign(root):
    """Mirror actual per-seed and per-baseline directory layouts."""
    entries=[]
    for key in NAMES:
        output=root/key;output.mkdir()
        kind='ours' if key=='ours' else 'foundation_supervised' if key in ('siglip2','dinov2') else 'zero_shot'
        entries.append({'key':key,'kind':kind,'output':str(output)})
        if key=='ours':
            for seed in (406,407,408):
                directory=output/f'seed_{seed}';directory.mkdir()
                metric=dict(example(),seed=seed,retrained=True)
                write_result(directory/'test',metric)
                checkpoint=directory/'inference.pt';checkpoint.write_bytes(str(seed).encode())
                (directory/'complete.json').write_text(json.dumps({'plan':{'seed':seed},
                    'metrics':metric,'inference_sha256':hashlib.sha256(checkpoint.read_bytes()).hexdigest()}))
        elif kind=='foundation_supervised':
            metrics=[]
            for seed in (406,407,408):
                metric=dict(example(),seed=seed);metrics.append(metric)
                write_result(output/'linear_ce'/f'seed_{seed}'/'test',metric)
            (output/'complete.json').write_text(json.dumps({'chosen_head':'linear_ce','results':metrics}))
        else:
            write_result(output,example());(output/'complete.json').write_text('{}')
            if key=='gaea':
                (output/'adapter_loading_proof.json').write_text(json.dumps({
                    'released_tensor_count':392,'loaded_tensor_count':392,'all_values_verified_after_loading':True}))
    return {'authorized_root':str(root),'entries':entries}


def test_complete_campaign_accepts_three_independent_seed_markers(tmp_path):
    campaign=complete_campaign(tmp_path)
    assert not (tmp_path/'ours/complete.json').exists()
    records,evidence=collect(campaign)
    assert len(records)==17
    assert next(r for r in records if r['key']=='ours')['runs']==3
    committed={r['path'] for r in evidence}
    for seed in (406,407,408):
        assert str(tmp_path/f'ours/seed_{seed}/complete.json') in committed
        assert str(tmp_path/f'ours/seed_{seed}/inference.pt') in committed


def test_report_refuses_unfinished_seed_and_changed_checkpoint(tmp_path):
    campaign=complete_campaign(tmp_path)
    marker=tmp_path/'ours/seed_408/complete.json';original=marker.read_bytes();marker.unlink()
    with pytest.raises(FileNotFoundError):collect(campaign)
    marker.write_bytes(original)
    (tmp_path/'ours/seed_406/inference.pt').write_bytes(b'changed')
    with pytest.raises(ValueError,match='Inference checkpoint changed'):collect(campaign)


def test_complete_html_uses_the_selected_method_and_named_figure_assets(tmp_path,monkeypatch):
    import geofusion.geobench_report as report
    campaign=complete_campaign(tmp_path);records,evidence=collect(campaign)
    monkeypatch.setattr(report,'plots',lambda *args:('<svg></svg>',)*3)
    monkeypatch.setattr(report,'pipeline_figure',lambda *args:'<svg></svg>')
    monkeypatch.setattr(report,'qualitative_cases',lambda *args:'<p>Fixture has no source photographs</p>')
    text=report.build_html(records,evidence,campaign,[],[],[],tmp_path)
    assert text.startswith('<!doctype html>')
    assert text.count('data-raster=')==4
    assert 'data-raster="pipeline.png"' in text
    assert 'StreetCLIP LoRA 672' in text and '124 nhãn' in text
    assert 'cả năm chỉ số được tính lại' in text
