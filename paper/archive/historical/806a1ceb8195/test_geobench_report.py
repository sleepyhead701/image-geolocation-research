import copy
import pytest
from geofusion.geobench_report import MANIFEST,aggregate_metrics,validate_metrics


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
