from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

import geofusion.streetclip_clahe as processing
import geofusion.streetclip_crop_experiments as task
import geofusion.streetclip_crop_fusion as fusion
from geobaseline.io import file_sha256, load_json
from geobaseline.preprocessing import FILL, mask_interface
from geofusion.foundation_train import CountryHead
from geofusion.residual_cache import atomic_json
from geofusion.streetclip_rerank import evaluate, local_scores, rerank
from geofusion.streetclip_views import overlapping_tiles


torch.set_num_threads(1)


def test_clahe_modifies_only_luminance_and_restores_exact_ui(monkeypatch):
    rng = np.random.default_rng(406)
    pixels = rng.integers(50, 150, (120, 240, 3), dtype=np.uint8)
    image = Image.fromarray(pixels)
    calls = []
    original_mask = processing.mask_interface

    def count_mask(im):
        calls.append(im.size)
        return original_mask(im)

    monkeypatch.setattr(processing, 'mask_interface', count_mask)
    converted = []
    original_convert = cv2.cvtColor

    def spy(values, code):
        result = original_convert(values, code)
        if code == cv2.COLOR_RGB2LAB:
            converted.append(result[..., 1:].copy())
        else:
            np.testing.assert_array_equal(values[..., 1:], converted[-1])
        return result

    monkeypatch.setattr(cv2, 'cvtColor', spy)
    tiles = processing.processed_tiles(image)
    assert calls == [image.size] and len(tiles) == 4
    for result, original, valid in zip(tiles, overlapping_tiles(mask_interface(image)),
                                      overlapping_tiles(processing.scene_mask(image.size))):
        mask = np.asarray(valid) == 0
        np.testing.assert_array_equal(np.asarray(result)[mask], np.asarray(original)[mask])
        if mask.any():
            np.testing.assert_array_equal(np.asarray(result)[mask], np.tile(FILL, (int(mask.sum()),1)))
    valid = np.ones(pixels.shape[:2], dtype=bool)
    identity = processing.luminance_clahe(pixels, valid, dict(processing.CLAHE, luminance_blend=0.))
    np.testing.assert_array_equal(np.asarray(identity), pixels)


def test_clahe_cache_resume_and_image_hash_checks(tmp_path, monkeypatch):
    root = tmp_path/'images'
    root.mkdir()
    rows = []
    for i in range(6):
        path = root/f'{i}.png'
        Image.new('RGB', (40,20), (i+1, 10, 30)).save(path)
        rows.append({'relative_path': path.name, 'sha256': file_sha256(path)})

    def encode(images, *args):
        values = torch.ones(len(images),4,768)
        values[:,:,0] = torch.tensor([im.getpixel((0,0))[0] for im in images])[:,None]
        return F.normalize(values, dim=-1)

    monkeypatch.setattr(processing, 'encode_tiles', encode)
    args = (rows, root, None, None, torch.device('cpu'), {'seed':406})
    processing.build_clahe_cache(tmp_path/'full', *args, workers=0, batch_size=2)
    calls = 0

    def fail(images, *args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('interrupted CLAHE')
        return encode(images)

    monkeypatch.setattr(processing, 'encode_tiles', fail)
    with pytest.raises(RuntimeError, match='interrupted CLAHE'):
        processing.build_clahe_cache(tmp_path/'resumed', *args, workers=0, batch_size=2)
    assert load_json(tmp_path/'resumed/progress.json')['completed'] == 2
    monkeypatch.setattr(processing, 'encode_tiles', encode)
    processing.build_clahe_cache(tmp_path/'resumed', *args, workers=0, batch_size=2)
    assert file_sha256(tmp_path/'full/crops.npy') == file_sha256(tmp_path/'resumed/crops.npy')
    Image.new('RGB',(40,20),(250,250,250)).save(root/'0.png')
    with pytest.raises(ValueError, match='fixed manifest'):
        processing.build_clahe_cache(tmp_path/'changed', *args, workers=0, batch_size=2)


@pytest.mark.parametrize('mode', ['crop_gate', 'candidate_gate'])
def test_attention_weights_context_candidates_and_exact_parameter_controls(mode):
    torch.manual_seed(407)
    candidates = F.normalize(torch.randn(6,8), dim=-1)
    gate = fusion.CropFusion(8,6,candidates,mode,4)
    control = fusion.CropFusion(8,6,candidates,mode+'_mlp_control',4)
    assert sum(p.numel() for p in gate.parameters()) == sum(p.numel() for p in control.parameters())
    assert not gate.candidates.requires_grad
    torch.nn.init.normal_(gate.out.weight)
    x, crops = torch.randn(3,8), torch.randn(3,4,8)
    scores, weights = gate(x,crops,True)
    torch.testing.assert_close(weights.sum(1), torch.ones_like(weights.sum(1)))
    assert weights.shape == ((3,4,6) if mode == 'candidate_gate' else (3,4))
    assert not torch.allclose(weights, gate(x*2,crops,True)[1])
    if mode == 'candidate_gate':
        assert not torch.allclose(weights[:,:,0], weights[:,:,1])
    permutation = torch.tensor([2,0,3,1])
    torch.testing.assert_close(scores, gate(x,crops[:,permutation]), atol=1e-5, rtol=1e-5)
    assert torch.isfinite(control(x,crops)).all()
    F.cross_entropy(scores, torch.tensor([0,1,2])).backward()
    assert gate.out.weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in gate.parameters())


def test_fusion_resume_is_bitwise_and_rejects_changed_mode(tmp_path, monkeypatch):
    torch.manual_seed(408)
    gx, crops = torch.randn(24,8), F.normalize(torch.randn(24,4,8), dim=-1)
    targets, base, embeddings = torch.arange(24)%6, torch.randn(24,6), torch.randn(6,8)
    labels = [str(i) for i in range(6)]
    support = [{'label':label,'train':'4','unique_images':'30'} for label in labels]
    args = (408,'candidate_gate',(gx,crops,targets,base),(gx[:12],crops[:12],targets[:12],base[:12]),
            embeddings,labels,support,torch.device('cpu'),{'baseline':'fixed'})
    config = dict(fusion.FUSION,epochs=3,batch_size=8,hidden=4)
    full = fusion.fit_fusion(tmp_path/'full',*args,config=config)
    save = fusion.save_checkpoint

    def interrupted(path,state):
        save(path,state)
        if Path(path).name == 'last.pt' and state['epoch'] == 1:
            raise RuntimeError('interrupted fusion')

    monkeypatch.setattr(fusion,'save_checkpoint',interrupted)
    with pytest.raises(RuntimeError,match='interrupted fusion'):
        fusion.fit_fusion(tmp_path/'resumed',*args,config=config)
    monkeypatch.setattr(fusion,'save_checkpoint',save)
    resumed = fusion.fit_fusion(tmp_path/'resumed',*args,config=config)
    assert (full['epoch'],full['weight']) == (resumed['epoch'],resumed['weight'])
    a = torch.load(tmp_path/'full/last.pt',weights_only=True)
    b = torch.load(tmp_path/'resumed/last.pt',weights_only=True)
    assert a['history'] == b['history']
    for key in a['model']:
        torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)
    with pytest.raises(ValueError,match='resume plan'):
        fusion.fit_fusion(tmp_path/'resumed',*args,config=dict(config,tau=0.))


@pytest.mark.parametrize('method', ['clahe','fusion','candidate'])
def test_full_three_seed_method_seals_before_test_and_replays_baseline(tmp_path, monkeypatch, method):
    labels = [str(i) for i in range(6)]
    support = [{'label':label,'train':'4','unique_images':'12' if i<3 else '30'} for i,label in enumerate(labels)]
    rows = [{'relative_path':f'{split}_{i}.jpg','split':split,'label_id':str(i%6),'label':labels[i%6]}
            for split,n in [('train',24),('val',12),('test',12)] for i in range(n)]
    args = SimpleNamespace(baseline=tmp_path/'base',output=tmp_path/'new',method=method)
    data = {'manifest_sha256':'fixed','split_counts':{'train':24,'val':12,'test':12}}
    proof = {}
    originals = {}
    for seed in task.SEEDS:
        torch.manual_seed(seed)
        folder = args.baseline/f'seed_{seed}'
        cache = folder/'features'
        cache.mkdir(parents=True)
        gx, crops = F.normalize(torch.randn(48,8),dim=-1), F.normalize(torch.randn(48,4,8),dim=-1)
        np.save(cache/'global.npy',gx.numpy())
        np.save(cache/'crops.npy',crops.numpy())
        np.save(cache/'clahe_test.npy',F.normalize(crops+.05,dim=-1).numpy())
        global_head, local = CountryHead(8,6).eval(), CountryHead(8,6).eval()
        torch.save({'head':global_head.state_dict(),'local_head':local.state_dict(),'lambda':.5},folder/'inference.pt')
        ids = list(range(36,48))
        records = rows[36:]
        with torch.no_grad():
            base = global_head(gx[ids])
            top,scores = rerank(base,local_scores(local,crops[ids],'classwise'),.5)
        evaluate(folder/'test',top,scores,torch.arange(12)%6,records,labels,support,'fixed',seed)
        proof[str(seed)] = {'bundle_sha256':file_sha256(folder/'inference.pt')}
        originals[seed] = {name:file_sha256(cache/name) for name in ('global.npy','crops.npy')}
    monkeypatch.setattr(task,'verify_sources',lambda *args:proof)
    monkeypatch.setattr(task,'CONFIG',dict(task.CONFIG,epochs=2,batch_size=8))
    monkeypatch.setattr(task,'FUSION',dict(task.FUSION,epochs=2,batch_size=8,hidden=4))
    monkeypatch.setattr(task,'prepare_clahe',lambda args,seed,*rest: args.baseline/f'seed_{seed}/features/clahe_test.npy')
    split = task.split_inputs
    events = []

    def guard(*args,**kwargs):
        which = args[3]
        events.append(which)
        if which == 'test':
            sealed = load_json(tmp_path/'new/selected_by_validation.json')
            assert sealed['test_used_for_selection'] is False
            assert len(sealed['per_seed']) == 6
            assert sealed['variant_chosen_by_validation'] in task.VARIANTS[method]
        return split(*args,**kwargs)

    monkeypatch.setattr(task,'split_inputs',guard)
    if method == 'clahe':
        for seed in task.SEEDS:
            atomic_json(args.baseline/f'seed_{seed}/features/complete.json',{'synthetic':True})
    result = task.run_experiment(args,labels,rows,support,data,torch.device('cpu'))
    assert result['training_runs'] == 6 and result['top5_preserved'] and result['baseline_replay_passed']
    assert events[:12] == ['train','val']*6
    scores = [r['top5_accuracy_mean'] for r in result['results']]
    assert len(set(scores)) == 1
    for seed in task.SEEDS:
        for name,sha in originals[seed].items():
            assert file_sha256(args.baseline/f'seed_{seed}/features'/name) == sha
    if method != 'clahe':
        for seed in task.SEEDS:
            params = [r['trainable_parameters'] for r in result['selection']['per_seed'] if r['seed']==seed]
            assert params[0] == params[1]
