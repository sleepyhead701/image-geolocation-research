import copy

import pytest
import torch

from geobaseline.resume import restore_schedule, resume_config


def original_run(completed=17):
    params = [torch.nn.Parameter(torch.tensor([1.])), torch.nn.Parameter(torch.tensor([2.]))]
    config = {'epochs': 20, 'patience': 5, 'lr_backbone': 1e-4, 'lr_head': 1e-3, 'batch_size': 32}
    optimizer = torch.optim.AdamW([{'params': [params[0]], 'lr': 1e-4},
                                   {'params': [params[1]], 'lr': 1e-3}])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
    for _ in range(completed):
        optimizer.zero_grad()
        (params[0].square() + params[1].square()).sum().backward()
        optimizer.step()
        scheduler.step()
    state = {'epoch': completed - 1, 'config': config.copy(), 'bad_epochs': 2,
             'optimizer': copy.deepcopy(optimizer.state_dict()),
             'scheduler': copy.deepcopy(scheduler.state_dict())}
    return optimizer, scheduler, config, state


def test_extension_preserves_adam_moments_and_starts_at_next_epoch_lr():
    optimizer, scheduler, config, state = original_run()
    config = resume_config(config, state, max_epochs=30, patience=5)
    before = copy.deepcopy(optimizer.state_dict())
    scheduler, extensions = restore_schedule(optimizer, scheduler, state, config)
    assert scheduler.T_max == 13
    assert [group['lr'] for group in optimizer.param_groups] == [group['lr'] for group in before['param_groups']]
    for key, values in before['state'].items():
        for name, expected in values.items():
            assert torch.equal(optimizer.state_dict()['state'][key][name], expected)
    rates = []
    for _ in range(13):
        rates.append(optimizer.param_groups[1]['lr'])
        optimizer.step()
        scheduler.step()
    assert all(a > b for a, b in zip(rates, rates[1:]))
    assert optimizer.param_groups[1]['lr'] == pytest.approx(0.0, abs=1e-15)
    assert extensions[0]['after_epoch'] == 17
    assert extensions[0]['bad_epochs_carried'] == 2


def test_second_resume_follows_identical_cosine_tail_without_reset():
    optimizer, scheduler, config, old = original_run()
    config = resume_config(config, old, max_epochs=30, patience=5)
    scheduler, extensions = restore_schedule(optimizer, scheduler, old, config)
    for _ in range(4):
        optimizer.step()
        scheduler.step()
    state = {'config': config.copy(), 'epoch': 20, 'bad_epochs': 1,
             'training_extensions': extensions, 'scheduler': copy.deepcopy(scheduler.state_dict())}
    other, other_scheduler, _, _ = original_run()
    other.load_state_dict(copy.deepcopy(optimizer.state_dict()))
    other_scheduler, actual_extensions = restore_schedule(other, other_scheduler, state, config)
    for _ in range(9):
        assert [g['lr'] for g in other.param_groups] == pytest.approx([g['lr'] for g in optimizer.param_groups])
        optimizer.step()
        scheduler.step()
        other.step()
        other_scheduler.step()
    assert actual_extensions == extensions
    assert other_scheduler.T_max == 13
    assert other.param_groups[1]['lr'] == pytest.approx(0.0, abs=1e-15)


def test_zero_lr_at_original_end_uses_small_explicit_fallback():
    optimizer, scheduler, config, state = original_run(completed=20)
    assert optimizer.param_groups[1]['lr'] == 0.0
    config = resume_config(config, state, max_epochs=30, patience=5)
    scheduler, extensions = restore_schedule(optimizer, scheduler, state, config)
    assert [g['lr'] for g in optimizer.param_groups] == pytest.approx([1e-6, 1e-5])
    assert scheduler.T_max == 10
    assert extensions[0]['checkpoint_lrs'] == [0.0, 0.0]


def test_regular_resume_retains_original_scheduler():
    optimizer, scheduler, config, state = original_run()
    scheduler, extensions = restore_schedule(optimizer, scheduler, state, resume_config(config, state))
    assert scheduler.state_dict() == state['scheduler']
    assert extensions == []


@pytest.mark.parametrize('kwargs,error', [
    ({'max_epochs': 19}, 'at least'), ({'patience': 0}, 'positive')])
def test_invalid_overrides_are_rejected(kwargs, error):
    _, _, config, state = original_run()
    with pytest.raises(ValueError, match=error):
        resume_config(config, state, **kwargs)


def test_only_explicit_epoch_and_patience_changes_are_allowed():
    _, _, config, state = original_run()
    changed = config | {'batch_size': 16}
    with pytest.raises(ValueError, match='configuration'):
        resume_config(changed, state, max_epochs=30)
    with pytest.raises(ValueError, match='require --resume'):
        resume_config(config, None, max_epochs=30)
