import copy
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from geofusion.geographic_cues import (CueSupervision, atomic_npz, probabilities_to_labels,
    prune_unsupported, validate_bank, validate_label_arrays)
from geofusion.geographic_cue_pipeline import validate_config


ROOT = Path(__file__).resolve().parents[1]


def bank():
    return json.loads((ROOT / 'configs/geographic_cues_v1.json').read_text())


def config():
    return json.loads((ROOT / 'configs/geographic_cue_pilot_20261210.json').read_text())


def test_bank_has_explicit_unknown_and_no_country_prompts():
    b = bank()
    assert len(validate_bank(b)) == 26 and len(b['groups']) == 8
    assert b['country_names_in_prompts'] is False
    for group in b['groups']:
        assert sum(bool(x.get('abstain')) for x in group['choices']) == 1
    broken = copy.deepcopy(b)
    broken['groups'].append(copy.deepcopy(broken['groups'][0]))
    with pytest.raises(ValueError, match='Repeated'):
        validate_bank(broken)


def test_teacher_abstains_on_unknown_and_ambiguous_groups():
    b = bank()
    probabilities = {}
    for group in b['groups']:
        n = len(group['choices'])
        p = np.full((3, n), .05 / (n - 1), dtype=np.float32)
        p[0, 0] = .95
        p[1] = .05 / (n - 1)
        p[1, -1] = .95  # unknown, not all-zero negative labels
        p[2] = 1 / n
        probabilities[group['id']] = p
    labels = probabilities_to_labels(probabilities, b)
    assert labels['mask'][0].all()
    assert not labels['mask'][1:].any()
    assert labels['targets'][0].sum() == len(b['groups'])
    assert np.count_nonzero(labels['group_strength'][1:]) == 0


def test_prune_does_not_train_negative_only_or_tiny_positive_concepts():
    targets = np.array([[1, 0, 1], [1, 0, 0], [0, 0, 0], [0, 0, 0]], dtype=np.float32)
    x = prune_unsupported({'targets': targets, 'mask': np.ones_like(targets, dtype=bool)},
                          minimum_positive=2, minimum_negative=2)
    assert x['enabled'].tolist() == [True, False, False]
    assert x['mask'][:, 0].all() and not x['mask'][:, 1:].any()


def test_pseudo_labels_require_exact_train_only_identity_and_atomic_roundtrip(tmp_path):
    rows = [{'relative_path': 'a.jpg', 'split': 'train'}, {'relative_path': 'b.jpg', 'split': 'train'}]
    targets = np.array([[1, 0], [0, 1]], dtype=np.float32)
    mask = np.ones_like(targets, dtype=bool)
    validate_label_arrays(['a.jpg', 'b.jpg'], targets, mask, rows, ['one', 'two'])
    with pytest.raises(ValueError, match='train-only'):
        validate_label_arrays(['b.jpg', 'a.jpg'], targets, mask, rows, ['one', 'two'])
    with pytest.raises(ValueError, match='train-only'):
        validate_label_arrays(['a.jpg', 'b.jpg'], targets, mask,
                              [rows[0], dict(rows[1], split='test')], ['one', 'two'])
    path = tmp_path / 'labels.npz'
    atomic_npz(path, paths=np.array(['a.jpg', 'b.jpg']), targets=targets, mask=mask)
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved['mask'], mask)
    assert not list(tmp_path.glob('.labels.npz*'))


def test_auxiliary_head_preserves_rng_and_backpropagates_to_shared_encoder():
    torch.manual_seed(405)
    before = torch.random.get_rng_state().clone()
    cues = CueSupervision(4, [[1, 0], [0, 1]], [[True, True], [False, False]],
                          seed=406, weight=.1, provenance={})
    assert torch.equal(before, torch.random.get_rng_state())
    features = torch.randn(2, 4, requires_grad=True)
    loss = cues.loss(features, torch.tensor([0, 1]))
    loss.backward()
    assert features.grad[0].abs().sum() > 0 and features.grad[1].abs().sum() == 0
    assert cues.head.weight.grad.abs().sum() > 0
    assert set(cues.state_dict()) == {'head.weight', 'head.bias'}


def tiny_case(tmp_path):
    from geobaseline.io import file_sha256
    from geofusion.foundation_train import CountryHead
    from geofusion.streetclip_adapt import LoRALinear
    from geofusion.osv_adapt import GLOBAL
    root = tmp_path / 'images'
    root.mkdir()
    rows = []
    for i in range(18):
        p = root / f'{i}.png'
        Image.new('RGB', (40, 20), (i * 9 + 1, 90, 40)).save(p)
        rows.append({'relative_path': p.name, 'sha256': file_sha256(p), 'label_id': str(i % 3),
                     'split': 'train' if i < 12 else 'val'})
    def encode(images, model, *args):
        x = torch.tensor([[im.getpixel((0, 0))[0] / 255, im.getpixel((0, 0))[1] / 255, .5, 1.] for im in images])
        return torch.nn.functional.normalize(model(x), dim=1)
    torch.manual_seed(406)
    model = LoRALinear(torch.nn.Linear(4, 4), rank=2, alpha=4)
    head = CountryHead(4, 3, scale=2.)
    cfg = dict(GLOBAL, epochs=2, patience=9, micro_batch=2, effective_batch=4, workers=0,
               checkpoint_steps=1, lr_head=.01, lr_lora=.01)
    args = (None, root, rows, ['0', '1', '2'],
            [{'label': str(i), 'train': '4', 'unique_images': '20'} for i in range(3)],
            torch.device('cpu'), {'test': 'semantic_cues'})
    targets = torch.tensor([[float(i % 2), float(i % 3 == 0)] for i in range(12)])
    return model, head, cfg, args, encode, targets


def test_zero_weight_preserves_original_training_and_cues_change_shared_lora(tmp_path):
    from geofusion.osv_adapt import train_global
    model, head, cfg, args, encode, targets = tiny_case(tmp_path)
    models, heads = [copy.deepcopy(model) for _ in range(3)], [copy.deepcopy(head) for _ in range(3)]
    for i, weight in enumerate([None, 0, .5]):
        cues = None if weight is None else CueSupervision(4, targets, torch.ones_like(targets, dtype=torch.bool),
                                                       seed=406, weight=weight, provenance={})
        train_global(tmp_path / str(i), 406, models[i], heads[i], *args,
                     config=cfg, encode_fn=encode, cue_supervision=cues)
    for key, value in models[0].state_dict().items():
        torch.testing.assert_close(value, models[1].state_dict()[key], rtol=0, atol=0)
    for key, value in heads[0].state_dict().items():
        torch.testing.assert_close(value, heads[1].state_dict()[key], rtol=0, atol=0)
    assert any(not torch.equal(v, models[2].state_dict()[k]) for k, v in models[0].state_dict().items())
    saved = torch.load(tmp_path / '2/last.pt', weights_only=True)
    assert 'cue_head' in saved and saved['spec']['geographic_cue_supervision']['weight'] == .5


def test_mid_epoch_resume_restores_auxiliary_head_and_matches_full_training(tmp_path, monkeypatch):
    import geofusion.osv_adapt as task
    model, head, cfg, args, encode, targets = tiny_case(tmp_path)
    another, another_head = copy.deepcopy(model), copy.deepcopy(head)
    def new_cues():
        return CueSupervision(4, targets, torch.ones_like(targets, dtype=torch.bool), seed=406,
                              weight=.5, provenance={'labels': 'immutable'})
    cues = new_cues()
    task.train_global(tmp_path / 'full', 406, model, head, *args, config=cfg, encode_fn=encode, cue_supervision=cues)
    save = task.save_checkpoint
    def interrupt(path, state):
        save(path, state)
        if Path(path).name == 'last.pt' and state.get('offset', 0) > 0:
            raise RuntimeError('interrupted')
    monkeypatch.setattr(task, 'save_checkpoint', interrupt)
    with pytest.raises(RuntimeError, match='interrupted'):
        task.train_global(tmp_path / 'resume', 406, another, another_head, *args,
                          config=cfg, encode_fn=encode, cue_supervision=new_cues())
    monkeypatch.setattr(task, 'save_checkpoint', save)
    resumed_cues = new_cues()
    task.train_global(tmp_path / 'resume', 406, another, another_head, *args,
                      config=cfg, encode_fn=encode, cue_supervision=resumed_cues)
    for key, value in model.state_dict().items():
        torch.testing.assert_close(value, another.state_dict()[key], rtol=0, atol=0)
    for key, value in cues.state_dict().items():
        torch.testing.assert_close(value, resumed_cues.state_dict()[key], rtol=0, atol=0)


def test_single_new_arm_config_rejects_baseline_retraining_and_runtime_gate():
    c = config()
    validate_config(c)
    for key, value in [('baseline_retraining', True), ('train_arms', ['baseline', 'geographic_cues']),
                       ('runtime_admission_gate', True), ('filter_train_images', True)]:
        broken = copy.deepcopy(c)
        broken[key] = value
        with pytest.raises(ValueError):
            validate_config(broken)
    broken = copy.deepcopy(c)
    broken['student']['tau'] = 1.
    with pytest.raises(ValueError, match='recipe'):
        validate_config(broken)
    broken = copy.deepcopy(c)
    broken['output'] = c['baseline'] + '/new_outputs'
    with pytest.raises(ValueError, match='separate'):
        validate_config(broken)


def test_run_fits_only_new_arm_without_timing_admission(tmp_path, monkeypatch):
    import geofusion.geographic_cue_pipeline as task
    import geofusion.geographic_cue_teacher as teacher
    import geofusion.lt_soups_recovery as sharing
    c = config()
    c.update(output=str(tmp_path / 'run'), implementation_sha256={}, cue_bank=str(ROOT / 'configs/geographic_cues_v1.json'))
    calls = []
    monkeypatch.setenv('SLURM_JOB_ID', '123')
    monkeypatch.setenv('SLURM_JOB_NAME', 'phuc_geo_cues')
    monkeypatch.setattr(sharing, 'sharing_guard', lambda *a: None)
    monkeypatch.setattr(task, 'setup', lambda c: ([], [], [], {}, {}, tmp_path))
    monkeypatch.setattr(task, 'protect_references', lambda c: {'unchanged': {}})
    monkeypatch.setattr(teacher, 'prepare_labels', lambda *a, **kw: calls.append('label'))
    monkeypatch.setattr(task, 'fit', lambda c: calls.append('fit_geographic_cues'))
    monkeypatch.setattr(task, 'evaluate', lambda c: calls.append('test_geographic_cues'))
    ticks = iter([0, 100000])  # elapsed time never gates/abandons a stage
    monkeypatch.setattr(task.time, 'monotonic', lambda: next(ticks))
    task.run(c)
    assert calls == ['label', 'fit_geographic_cues', 'test_geographic_cues']
    done = json.loads((tmp_path / 'run/complete.json').read_text())
    assert done['baseline_retrained'] is False and done['reference_inputs_unchanged']


def test_real_tiny_siglip2_supports_current_embedding_api():
    from transformers import Siglip2Config, Siglip2Model, Siglip2TextConfig, Siglip2VisionConfig
    from geofusion.geographic_cue_teacher import feature_tensor
    text = Siglip2TextConfig(vocab_size=100, hidden_size=16, intermediate_size=32,
                            num_hidden_layers=1, num_attention_heads=2, max_position_embeddings=8,
                            projection_size=16)
    vision = Siglip2VisionConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                                num_attention_heads=2, num_patches=4, patch_size=2)
    model = Siglip2Model(Siglip2Config(text_config=text.to_dict(), vision_config=vision.to_dict())).eval()
    with torch.no_grad():
        t = feature_tensor(model.get_text_features(input_ids=torch.ones(2, 8, dtype=torch.long),
                                                  attention_mask=torch.ones(2, 8, dtype=torch.long)))
        v = feature_tensor(model.get_image_features(pixel_values=torch.rand(1, 4, 12),
            pixel_attention_mask=torch.ones(1, 4, dtype=torch.long), spatial_shapes=torch.tensor([[2, 2]])))
    assert t.shape == (2, 16) and v.shape == (1, 16)
    assert torch.isfinite(t).all() and torch.isfinite(v).all()


def test_review_bundle_is_deterministic_readonly_reference_and_has_no_submission(tmp_path):
    import tarfile
    from hpc.prepare_geographic_cue_review import build
    one, two = build(tmp_path / 'one'), build(tmp_path / 'two')
    assert one['source_archive_sha256'] == two['source_archive_sha256']
    assert one['job_id'] is None and one['baseline_retraining'] is False
    assert one['status'] == 'DRAFT_NOT_SUBMITTED'
    assert one['train_arms'] == ['geographic_cues']
    with tarfile.open(one['source_archive']) as tar:
        c = json.load(tar.extractfile('configs/geographic_cue_pilot_20261210.json'))
        assert c['baseline_read_only'] and c['baseline_retraining'] is False
        script = tar.extractfile('hpc/run_geographic_cue_pilot_35gb.sbatch').read().decode()
        for path in (ROOT / 'artifacts/streetclip_visual_split_20261110').iterdir():
            if path.is_file():
                name = path.relative_to(ROOT).as_posix()
                assert tar.extractfile(name).read() == path.read_bytes(), name
        metadata = tmp_path / 'metadata'
        metadata.mkdir()
        for name in ('labels.json', 'summary.json', 'class_support.csv', 'manifest.csv'):
            (metadata / name).write_bytes(tar.extractfile('artifacts/streetclip_visual_split_20261110/' + name).read())
        from geobaseline.io import load_prepared
        labels, rows, _, summary = load_prepared(metadata)
        assert len(labels) == 124 and len(rows) == 49996
        assert summary['manifest_sha256'] == c['manifest_sha256']
    assert '#SBATCH --gres=gpu:2g.35gb:1' in script
    assert 'timeout --' not in script and 'sbatch ' not in script
