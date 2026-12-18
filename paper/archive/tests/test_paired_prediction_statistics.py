import numpy as np
import pytest

from geofusion.paired_prediction_statistics import metrics,group_strata,draw_weights,paired_bootstrap,seed_signflip


def test_group_draws_keep_pairs_together_and_every_class_supported():
    y=np.array([0,0,0,1,1,2]);g=np.array(['a','a','b','c','d','e'])
    _,inverse,strata=group_strata(y,g)
    rng=np.random.default_rng(4)
    for _ in range(30):
        w=draw_weights(rng,inverse,strata)
        assert w[0]==w[1]
        assert all(w[y==label].sum()>0 for label in np.unique(y))
    with pytest.raises(ValueError):group_strata([0,1],['same','same'])


def test_metrics_count_false_positives_across_all_classes():
    y=np.array([0,1,2]);p=np.array([0,0,3]);active=np.array([True,True,True,False])
    m=metrics(y,p,np.array([True,True,False]),np.ones(3),4,active,np.array([10,10,30,1]))
    assert m[0]==pytest.approx(1/3) and m[1]==pytest.approx(2/3)
    assert m[2]==pytest.approx((2/3)/3)
    assert m[3]==pytest.approx((2/3)/2)


def test_identical_methods_zero_intervals_and_seed_signflip_is_exact():
    y=np.tile(np.arange(3),3);g=np.arange(9)
    pred=np.stack([y,y,np.roll(y,1)])
    top5=np.ones_like(pred,dtype=bool)
    r,a,b=paired_bootstrap(y,g,pred,pred,top5,top5,3,np.array([10,30,50]),replicates=100,seed=2)
    assert np.count_nonzero(a)==np.count_nonzero(b)==0
    for m in r['metrics'].values():
        assert m['observed_delta_pp']==0 and m['exact_two_sided_seed_signflip_p']==1
    assert seed_signflip(np.array([[1.],[1.],[1.]]))[0]==.25
