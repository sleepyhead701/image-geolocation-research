import copy

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from geobaseline.io import file_sha256
from geofusion.cache import canonical_hash
from geofusion.foundation_train import CountryHead, classifier_loss
from geofusion.residual_cache import atomic_json
from geofusion.streetclip_linear_la import adapted_view, validate_adapted_source

torch.set_num_threads(1)


def test_linear_bias_and_weights_receive_prior_adjusted_ce_gradients():
    torch.manual_seed(406)
    head=CountryHead(4,3,'linear')
    x=torch.randn(5,4);y=torch.tensor([0,1,2,2,2]);counts=[90,9,1]
    logits=head(x)
    plain=classifier_loss(logits,y,'ce',counts)
    tau0=classifier_loss(logits,y,'logit_adjusted',counts,0.)
    torch.testing.assert_close(plain,tau0)
    loss=classifier_loss(logits,y,'logit_adjusted',counts,.5)
    expected=F.cross_entropy(logits+.5*(torch.tensor(counts)/sum(counts)).log(),y)
    torch.testing.assert_close(loss,expected)
    loss.backward()
    assert torch.isfinite(head.linear.weight.grad).all() and torch.isfinite(head.linear.bias.grad).all()
    assert head.linear.bias.grad.abs().sum()>0
    # Loss adjustment has not changed the inference logits or inserted a second prior.
    torch.testing.assert_close(head(x),logits)


def test_adapted_view_keeps_exact_bytes_and_rejects_swapped_seed(tmp_path):
    source=tmp_path/'original';source.mkdir()
    rows=[{'relative_path':f'{i}.jpg'} for i in range(4)]
    values=np.arange(12,dtype='float32').reshape(4,3)
    np.save(source/'global.npy',values)
    atomic_json(source/'paths.json',[r['relative_path'] for r in rows])
    spec={'manifest_sha256':'manifest','seed':406,'checkpoint_sha256':'adapter406','global_width_height':[672,294]}
    original={'spec':spec,'fingerprint':canonical_hash(spec),'images':4,'dimension':3,
              'sha256':{n:file_sha256(source/n) for n in ('global.npy','paths.json')}}
    atomic_json(source/'complete.json',original)
    view=tmp_path/'view'
    adapted_view(source,view,rows,'manifest',406,'adapter406')
    np.testing.assert_array_equal(np.load(view/'features.npy'),values)
    assert file_sha256(view/'features.npy')==file_sha256(source/'global.npy')
    adapted_view(source,view,rows,'manifest',406,'adapter406')
    with pytest.raises(ValueError,match='different seed'):
        validate_adapted_source(source,rows,'manifest',407,'adapter406')
    reversed_rows=list(reversed(rows))
    with pytest.raises(ValueError,match='row order'):
        validate_adapted_source(source,reversed_rows,'manifest',406,'adapter406')
    changed=values.copy();changed[0,0]+=1;np.save(view/'features.npy',changed)
    with pytest.raises(ValueError,match='input changed'):
        adapted_view(source,view,rows,'manifest',406,'adapter406')
    np.testing.assert_array_equal(np.load(source/'global.npy'),values)
