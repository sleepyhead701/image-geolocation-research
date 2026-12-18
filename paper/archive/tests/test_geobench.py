import numpy as np
import pytest
from geobaseline.metrics import summarize
from geofusion.geobench_metrics import parse_countries,ranked_metrics


def test_unknown_does_not_promote_second_prediction():
    labels=['A','B','C','D','E']
    raw='{"predictions":["unknown","B","A","C","D"]}'
    ids,d=parse_countries(raw,labels)
    assert ids==[-1,1,0,2,3] and d['invalid_names']==1
    ids,_=parse_countries(raw,labels,filter_invalid=True)
    assert ids==[1,0,2,3,-1]


def test_schema_and_exact_matching():
    assert parse_countries('{"predictions":["A"]}',['A'])[0]==[-1]*5
    assert parse_countries('{"predictions":["a","AA","A","A","A"]}',['A'])[1]=={
        'invalid_schema':False,'invalid_names':1,'duplicates':3}


def test_invalid_top1_still_counts_in_recall_and_cohort_false_positives():
    labels=['rare','common']
    support=[{'unique_images':2,'train':1},{'unique_images':1000,'train':800}]
    ids=[[-1,0,1,-1,-1],[0,1,-1,-1,-1],[0,1,-1,-1,-1]]
    m,_=ranked_metrics([0,0,1],ids,labels,support)
    # Rare: TP=1, FN=1, FP=1 -> F1=1/2; common F1=0.
    assert m['samples']==3 and m['top1_accuracy']==pytest.approx(1/3)
    assert m['macro_f1_supported']==.25 and m['top5_accuracy']==1.
    assert m['cohorts_by_unique_image_count']['1-19']['macro_f1_supported']==.5


def test_identical_to_legacy_metrics_for_all_valid_predictions():
    rng=np.random.default_rng(6);k=8;n=101
    y=rng.integers(k,size=n)
    ids=np.argsort(rng.random((n,k)),axis=1)[:,:5]
    cm=np.zeros((k,k),dtype=int);np.add.at(cm,(y,ids[:,0]),1)
    c3=np.bincount(y[(ids[:,:3]==y[:,None]).any(1)],minlength=k)
    c5=np.bincount(y[(ids==y[:,None]).any(1)],minlength=k)
    labels=list(map(str,range(k)))
    support=[{'train':10,'unique_images':i*30+2} for i in range(k)]
    new,_=ranked_metrics(y,ids,labels,support)
    old,_=summarize(cm,c3,c5,0.,labels,support)
    for key in ('top1_accuracy','top5_accuracy','macro_f1_supported'):
        assert new[key]==old[key]
    for bucket in ('1-19','20-99'):
        assert new['cohorts_by_unique_image_count'][bucket]['macro_f1_supported']==old['cohorts_by_unique_image_count'][bucket]['macro_f1_supported']
