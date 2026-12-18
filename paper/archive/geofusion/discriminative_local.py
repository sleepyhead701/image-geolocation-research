"""Training-free local evidence conditioned on pairs in a fixed candidate set."""
import itertools
import math

import numpy as np

METHODS=('E0_baseline','E1_mean','E2_max','E3_pair_uniform','E4_pair_softmax','E5_pair_softmax_plus_lme')


def pair_evidence(logits,temperature=None,return_details=False):
    """logits: N x R x K; delta(A,B) retains its sign; weights are symmetric."""
    z=np.asarray(logits,dtype=np.float64)
    if z.ndim!=3 or z.shape[1]<1 or z.shape[2]<2 or not np.isfinite(z).all():
        raise ValueError('Expected finite image x region x candidate logits')
    if temperature is not None and (not np.isfinite(temperature) or temperature<=0):
        raise ValueError('Temperature must be finite and positive')
    k=z.shape[2];a,b=np.triu_indices(k,1)
    delta=z[:,:,a]-z[:,:,b]
    if temperature is None:
        weights=np.full_like(delta,1/z.shape[1])
    else:
        # Remove the per-pair maximum before division to avoid overflow at small T.
        maximum=np.abs(delta).max(axis=1,keepdims=True)
        with np.errstate(over='ignore',under='ignore'):
            exponent=(np.abs(delta)-maximum)/temperature
            weights=np.exp(exponent)
        weights/=weights.sum(axis=1,keepdims=True)
    margins=(weights*delta).sum(axis=1)
    p=np.zeros((len(z),k),dtype=np.float64)
    # Each unordered pair is calculated once; antisymmetry holds by construction.
    for t,(i,j) in enumerate(zip(a,b)):
        p[:,i]+=margins[:,t];p[:,j]-=margins[:,t]
    p/=k-1
    if return_details:
        return p,{'pairs':np.stack((a,b),axis=1),'delta':delta,'weights':weights,'margins':margins}
    return p


def lme(logits):
    z=np.asarray(logits,dtype=np.float64);maximum=z.max(axis=1)
    return maximum+np.log(np.exp(z-maximum[:,None,:]).mean(axis=1))


def local_feature(logits,method,temperature=None):
    if method in ('E0_baseline','E0_retuned'):return lme(logits)
    if method=='E1_mean':return np.asarray(logits,dtype=np.float64).mean(axis=1)
    if method=='E2_max':return np.asarray(logits,dtype=np.float64).max(axis=1)
    if method=='E3_pair_uniform':return pair_evidence(logits)
    if method in ('E4_pair_softmax','E5_pair_softmax_plus_lme'):return pair_evidence(logits,temperature)
    raise ValueError('Unknown local evidence method')


def combine(data,method,local_weight,dense_weight,temperature=None):
    """S0 is retained losslessly; update local/dense contributions by deltas.

    local_weight is the mean-logit-equivalent coefficient gamma. For pair
    methods raw alpha=(K-1)/K*gamma. E3 then differs from E1 only by an
    image-wise constant, including when G and D are present.
    """
    base=np.asarray(data['baseline'],dtype=np.float64)
    if method=='E0_baseline':return base.copy()
    result=base+(dense_weight-data['base_beta'])*data['dense']
    if method=='E0_retuned' and local_weight==data['base_lambda'] and dense_weight==data['base_beta']:
        return base.copy()
    if method=='E5_pair_softmax_plus_lme' and local_weight==0:
        return result
    feature=local_feature(data['logits'],method,temperature)
    scale=(data['logits'].shape[2]-1)/data['logits'].shape[2] if 'pair_' in method else 1.
    if method=='E5_pair_softmax_plus_lme':return result+local_weight*scale*feature
    return result-data['base_lambda']*data['old_lme']+local_weight*scale*feature


def top5(scores,candidates):
    scores=np.asarray(scores)
    if scores.shape!=candidates.shape or scores.shape[1]!=10 or not np.isfinite(scores).all():
        raise ValueError('Expected ten finite scores for the fixed global candidate pool')
    order=np.argsort(-scores,axis=1,kind='stable')[:,:5]
    return np.take_along_axis(candidates,order,axis=1),np.take_along_axis(scores,order,axis=1)


def metrics(ids,y,counts):
    ids=np.asarray(ids);y=np.asarray(y,dtype=np.int64);classes=len(counts)
    if ids.shape!=(len(y),5):raise ValueError('Return five predictions for every image')
    true=np.bincount(y,minlength=classes);pred=np.bincount(ids[:,0],minlength=classes)
    correct=ids[:,0]==y;tp=np.bincount(y[correct],minlength=classes)
    f1=np.divide(2*tp,true+pred,out=np.zeros(classes,dtype=float),where=(true+pred)>0)
    active=true>0
    result={'top1_accuracy':float(correct.mean()),'top5_accuracy':float((ids==y[:,None]).any(1).mean()),
            'macro_f1_supported':float(f1[active].mean()),'samples':len(y)}
    for name,low,high in [('1-19',1,19),('20-99',20,99),('100-499',100,499),('500+',500,float('inf'))]:
        selected=active&(counts>=low)&(counts<=high)
        result['macro_f1_'+name]=float(f1[selected].mean()) if selected.any() else 0.
    return result


def search(data,method,grid,temperatures,counts,progress=None,dense_grid=None):
    """Select with validation labels only; keep all scores for audit of the grid."""
    labels=data['y'];candidates=data['candidates'];history=[];best=None;chosen=None
    temps=temperatures if 'softmax' in method else [None]
    for temperature in temps:
        feature=local_feature(data['logits'],method,temperature)
        scale=.9 if 'pair_' in method else 1.
        for a,b in itertools.product(grid,grid if dense_grid is None else dense_grid):
            # Cache local features/45-pair weights once per T, not once per grid entry.
            value=data['baseline']+(b-data['base_beta'])*data['dense']
            if method!='E5_pair_softmax_plus_lme':value=value-data['base_lambda']*data['old_lme']
            value=value+a*scale*feature
            if method=='E0_retuned' and a==data['base_lambda'] and b==data['base_beta']:
                value=data['baseline']
            if method=='E5_pair_softmax_plus_lme' and a==0:
                value=data['baseline']+(b-data['base_beta'])*data['dense']
            ids,_=top5(value,candidates);m=metrics(ids,labels,counts)
            entry={'local_weight':a,'raw_pair_coefficient':a*scale if 'pair_' in method else None,
                   'dense_weight':b,'temperature':temperature,'val_macro_f1':m['macro_f1_supported'],
                   'val_top1':m['top1_accuracy'],'val_rare_f1':m['macro_f1_1-19']}
            history.append(entry)
            # Prefer retaining the frozen beta, smaller evidence coefficient, then larger T.
            rank=(entry['val_macro_f1'],entry['val_top1'],-abs(b-data['base_beta']),-a,
                  float('inf') if temperature is None else temperature)
            if best is None or rank>best:best=rank;chosen=entry
        if progress:progress(method,temperature,chosen)
    return dict(chosen,test_used_for_selection=False,method=method),history
