import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import geobaseline.train as training
from geobaseline.preprocessing import PREPROCESSING_VERSION
from geobaseline.train import train_epoch


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.features = torch.nn.Linear(3, 4)
        self.classifier = torch.nn.Linear(4, 2)

    def forward(self, value):
        return self.classifier(self.features(value))


def test_accumulation_matches_full_batch_including_partial_tail():
    torch.manual_seed(406)
    model = SmallModel()
    reference = copy.deepcopy(model)
    images = torch.randn(5, 3)
    targets = torch.tensor([0, 1, 1, 0, 1])
    loader = DataLoader(TensorDataset(images, targets, torch.arange(5)), batch_size=2)
    weights = torch.tensor([0.7, 1.3])
    optimizer = torch.optim.SGD(model.parameters(), lr=0.03)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.03)
    stats = train_epoch(model, model, loader, optimizer, torch.amp.GradScaler("cuda", enabled=False),
                        weights, torch.device("cpu"), {"freeze_batchnorm": False, "amp": False,
                        "accumulation_steps": 2, "gradient_clip": 1000000.0}, head_only=False)
    for start, stop in [(0, 4), (4, 5)]:
        reference_optimizer.zero_grad()
        losses = torch.nn.functional.cross_entropy(reference(images[start:stop]), targets[start:stop], reduction="none")
        (losses * weights[targets[start:stop]]).mean().backward()
        reference_optimizer.step()
    assert stats["optimizer_steps"] == 2 and stats["skipped_amp_steps"] == 0
    for actual, expected in zip(model.parameters(), reference.parameters()):
        assert torch.allclose(actual, expected, atol=1e-7)


@pytest.mark.parametrize('completed,limit,bad_epochs,expected_completed', [
    (17, 20, 3, 19),  # Count carried over: only two more non-improving epochs.
    (17, 20, 5, 17),  # Already stopped: do not silently reset patience.
    (29, 30, 0, 30),  # A previously extended run must stop at 30 total.
])
def test_trainer_resume_obeys_existing_patience_and_total_limit(
        tmp_path, monkeypatch, completed, limit, bad_epochs, expected_completed):
    config = training.DEFAULT_CONFIG | {'epochs': limit, 'batch_size': 2, 'num_workers': 0,
                                        'amp': False, 'pretrained': False}
    model = SmallModel()
    optimizer = torch.optim.AdamW([
        {'params': model.features.parameters(), 'lr': config['lr_backbone']},
        {'params': model.classifier.parameters(), 'lr': config['lr_head']}],
        weight_decay=config['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=limit)
    for _ in range(completed):
        optimizer.zero_grad()
        model(torch.ones(2, 3)).square().mean().backward()
        optimizer.step()
        scheduler.step()
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': scheduler.state_dict(), 'scaler': {}, 'epoch': completed - 1,
             'best_score': 0.8, 'bad_epochs': bad_epochs,
             'history': [{'epoch': i + 1, 'val_macro_f1_supported': 0.5} for i in range(completed)],
             'config': config, 'labels': ['A', 'B'], 'world_size': 1,
             'manifest_sha256': 'same', 'preprocessing_version': PREPROCESSING_VERSION,
             'smoke_run': False}
    output = tmp_path / 'run'
    output.mkdir()
    torch.save(state, output / 'last.pt')
    torch.save(state, output / 'best.pt')
    best_before = (output / 'best.pt').read_bytes()
    config_file = tmp_path / 'config.json'
    config_file.write_text(json.dumps(config))
    records = [{'split': 'train'}] * 4 + [{'split': 'val'}] * 2
    monkeypatch.setattr(training, 'load_prepared', lambda _: (
        ['A', 'B'], records, [{'train': 2}, {'train': 2}], {'manifest_sha256': 'same'}))
    monkeypatch.setattr(training, 'build_model', lambda *args: SmallModel())

    def dataset(root, rows, config, training=False):
        n = len(rows)
        return TensorDataset(torch.ones(n, 3), torch.arange(n) % 2, torch.arange(n))

    monkeypatch.setattr(training, 'StreetDataset', dataset)
    validation_calls = []

    def evaluate(*args, **kwargs):
        validation_calls.append(True)
        return {'macro_f1_supported': 0.5, 'unweighted_nll': 0.7, 'top1_accuracy': 0.5,
                'top3_accuracy': 1.0, 'top5_accuracy': 1.0, 'evaluated_labels': 2}, None, None, None

    monkeypatch.setattr(training, 'evaluate', evaluate)
    training.run(SimpleNamespace(config=config_file, device='cpu', cpu_threads=1, prepared='prepared',
                                data_root='images', output=output, resume=output / 'last.pt',
                                max_train_batches=None, max_val_batches=None,
                                extend_epochs=30, resume_patience=5))
    actual = torch.load(output / 'last.pt', weights_only=True)
    assert actual['epoch'] + 1 == expected_completed
    assert len(validation_calls) == expected_completed - completed
    assert (output / 'best.pt').read_bytes() == best_before
    plan = json.loads((output / 'resume_plan.json').read_text())
    assert plan['max_epochs'] == 30 and plan['patience'] == 5
    assert plan['bad_epochs_carried'] == bad_epochs
    assert len(actual['history']) == expected_completed
    if expected_completed > completed:
        assert actual['config']['epochs'] == 30
        assert actual['bad_epochs'] == bad_epochs + expected_completed - completed
        if limit == 20:
            assert actual['history'][completed]['lr_head'] == state['optimizer']['param_groups'][1]['lr']
            assert actual['training_extensions'][0]['after_epoch'] == completed
        assert int(actual['optimizer']['state'][0]['step'].item()) == completed + 2 * (expected_completed - completed)
