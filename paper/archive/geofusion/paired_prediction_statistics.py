"""Paired class-stratified visual-group bootstrap, with seed sensitivity.

One shared group draw is used for both methods and every seed. Metrics are
computed per seed before averaging; repeated predictions of an image are not
treated as independent observations. Fixed supported labels retain the metric
definition across resamples.
"""
import itertools
import numpy as np

FIELDS=('top1_accuracy','top5_accuracy','macro_f1_supported','macro_f1_1-19','macro_f1_20-99')


def metrics(targets, predictions, correct5, weights, classes, active, cohort_sizes):
    cm=np.bincount(targets*classes+predictions,weights=weights,minlength=classes*classes).reshape(classes,classes)
    tp=np.diag(cm);denominator=cm.sum(0)+cm.sum(1)
    f1=np.divide(2*tp,denominator,out=np.zeros(classes),where=denominator>0)
    n=weights.sum()
    result=[tp.sum()/n,np.dot(weights,correct5)/n,f1[active].mean()]
    for low,high in ((1,19),(20,99)):
        chosen=active & (cohort_sizes>=low) & (cohort_sizes<=high)
        result.append(f1[chosen].mean() if chosen.any() else np.nan)
    return np.asarray(result)


def group_strata(targets,groups):
    names,inverse=np.unique(groups,return_inverse=True)
    group_labels=np.full(len(names),-1,dtype=int)
    for g,label in zip(inverse,targets):
        if group_labels[g] not in (-1,label):raise ValueError('A visual group crosses labels')
        group_labels[g]=label
    strata=[np.flatnonzero(group_labels==label) for label in np.unique(targets)]
    return names,inverse,strata


def draw_weights(rng,inverse,strata):
    counts=np.zeros(inverse.max()+1,dtype=np.int64)
    for ids in strata:
        counts[ids]=rng.multinomial(len(ids),np.full(len(ids),1/len(ids)))
    return counts[inverse].astype(float)


def seed_signflip(delta):
    signs=np.asarray(list(itertools.product((-1.,1.),repeat=len(delta))))
    null=(signs[:,:,None]*delta[None,:,:]).mean(axis=1)
    observed=delta.mean(axis=0)
    return (np.abs(null)>=np.abs(observed)[None,:]-1e-14).mean(axis=0)


def paired_bootstrap(targets,groups,base_pred,new_pred,base_top5,new_top5,classes,cohort_sizes,
                     *,replicates=10000,seed=20261207,progress=None):
    targets=np.asarray(targets,dtype=int);groups=np.asarray(groups)
    base_pred,new_pred=np.asarray(base_pred),np.asarray(new_pred)
    base_top5,new_top5=np.asarray(base_top5),np.asarray(new_top5)
    if (base_pred.shape!=new_pred.shape or base_pred.ndim!=2 or base_pred.shape[1]!=len(targets)
            or base_top5.shape!=base_pred.shape or new_top5.shape!=base_pred.shape or replicates<100):
        raise ValueError('Expected paired seed-by-image arrays and at least 100 replicates')
    active=np.bincount(targets,minlength=classes)>0
    names,inverse,strata=group_strata(targets,groups)
    count=len(base_pred)
    def evaluate(weights):
        return np.stack([metrics(targets,new_pred[s],new_top5[s],weights,classes,active,cohort_sizes)
                       -metrics(targets,base_pred[s],base_top5[s],weights,classes,active,cohort_sizes)
                         for s in range(count)])
    observed=evaluate(np.ones(len(targets)))
    conditional=np.empty((replicates,len(FIELDS)));hierarchical=np.empty_like(conditional)
    rng=np.random.default_rng(seed)
    for i in range(replicates):
        differences=evaluate(draw_weights(rng,inverse,strata))
        conditional[i]=differences.mean(0)
        hierarchical[i]=differences[rng.integers(0,count,size=count)].mean(0)
        if progress and (i+1)%1000==0:progress(i+1,replicates)
    results={}
    exact=seed_signflip(observed)
    for j,field in enumerate(FIELDS):
        results[field]={'observed_delta_pp':float(100*observed[:,j].mean()),
            'conditional_group_bootstrap_95ci_pp':(100*np.quantile(conditional[:,j],[.025,.975])).tolist(),
            'hierarchical_seed_group_bootstrap_95ci_pp':(100*np.quantile(hierarchical[:,j],[.025,.975])).tolist(),
            'conditional_bootstrap_fraction_delta_positive':float((conditional[:,j]>0).mean()),
            'hierarchical_bootstrap_fraction_delta_positive':float((hierarchical[:,j]>0).mean()),
            'exact_two_sided_seed_signflip_p':float(exact[j]),
            'per_seed_delta_pp':(100*observed[:,j]).tolist()}
    return {'replicates':replicates,'random_seed':seed,'images':len(targets),'visual_groups':len(names),
            'supported_labels':int(active.sum()),'seeds_count':count,'metrics':results},conditional,hierarchical
