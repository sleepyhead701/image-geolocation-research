"""Small CPU integration check for all new feature interfaces and head fitting."""
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geofusion.foundation_train import CountryHead
from geofusion.streetclip_lora_rerank import CONFIG, fit_reranker
from geofusion.streetclip_xai_rerank import BRANCHES, branch_features, lock_candidates
from geofusion.streetclip_rerank import local_scores, rerank

torch.set_num_threads(1)
torch.manual_seed(406)
device = torch.device('cpu')
with tempfile.TemporaryDirectory(dir=ROOT/'tmp', prefix='xai_integration_') as temporary:
    root = Path(temporary)
    rows = [dict(split='train' if i < 48 else 'val' if i < 60 else 'test') for i in range(72)]
    for name in ('random', 'gradcam', 'finer', 'uniform_dense', 'xai_dense'):
        x = torch.nn.functional.normalize(torch.randn(72, 4 if name in ('random','gradcam','finer') else 1, 8), dim=-1)
        np.save(root/(name+'.npy'), x.numpy())
    old = torch.nn.functional.normalize(torch.randn(72, 4, 8), dim=-1)
    g = CountryHead(8, 6).eval().requires_grad_(False)
    local = CountryHead(8, 6).eval().requires_grad_(False)
    global_logits = g(old.mean(1))
    full = global_logits+.5*local_scores(local, old, 'classwise')
    val_base = lock_candidates(full[48:60], global_logits[48:60])
    labels = [str(i) for i in range(6)]
    support = [dict(label=str(i), train='8', unique_images='12' if i < 3 else '30') for i in range(6)]
    for branch in BRANCHES:
        x = branch_features(root, branch, rows, device, 'train', old[:48])
        vx = branch_features(root, branch, rows, device, 'val', old[48:60])
        choice = fit_reranker(root/'heads'/branch, 406,
            (x, torch.arange(48)%6, full[:48]), (vx, torch.arange(12)%6, val_base),
            labels, support, device, {'branch': branch}, config=dict(CONFIG, epochs=2, batch_size=16))
        selected = torch.load(root/'heads'/branch/'best.pt', weights_only=True)
        head = CountryHead(x.shape[-1], 6).eval()
        head.load_state_dict(selected['model'])
        with torch.no_grad():
            ids,_ = rerank(val_base, local_scores(head, vx, 'classwise'), choice['weight'])
        assert torch.equal(ids.sort(1).values, global_logits[48:60].topk(5, dim=1).indices.sort(1).values)
        assert x.shape[2] == (16 if branch.endswith('fusion') else 8)
        assert torch.isfinite(x).all()
        print(branch, tuple(x.shape), 'OK', flush=True)
print('All 8 feature/head integration paths passed')
