import io
from pathlib import Path
import zipfile

import pytest
import torch

from geobaseline.checkpoint_archive import rebuild_extracted_checkpoint


def extracted_training_state(folder):
    model = torch.nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model(torch.ones(2, 3)).square().mean().backward()
    optimizer.step()
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'scheduler': {'T_max': 20, 'last_epoch': 17}, 'scaler': {'scale': 2048.0},
             'epoch': 16, 'config': {'epochs': 20}, 'labels': ['A', 'B'],
             'history': [{'epoch': 17, 'val_macro_f1_supported': 0.3432}],
             'best_score': 0.3432, 'bad_epochs': 0, 'manifest_sha256': 'original-split',
             'preprocessing_version': 'original', 'world_size': 2}
    buffer = io.BytesIO()
    torch.save(state, buffer)
    with zipfile.ZipFile(buffer) as archive:
        archive.extractall(folder)
        originals = {name: archive.read(name) for name in archive.namelist()}
    return state, folder / 'archive', originals


def test_rebuilt_checkpoint_preserves_model_adam_amp_and_all_archive_records(tmp_path):
    expected, source, records = extracted_training_state(tmp_path / 'input')
    rebuilt = rebuild_extracted_checkpoint(source, tmp_path / 'working/last.pt')
    actual = torch.load(rebuilt, map_location='cpu', weights_only=True)
    assert actual.keys() == expected.keys()
    for name, tensor in expected['model'].items():
        assert torch.equal(actual['model'][name], tensor)
    for index, state in expected['optimizer']['state'].items():
        for key, value in state.items():
            assert torch.equal(actual['optimizer']['state'][index][key], value)
    assert actual['optimizer']['param_groups'] == expected['optimizer']['param_groups']
    for key in expected.keys() - {'model', 'optimizer'}:
        assert actual[key] == expected[key]
    with zipfile.ZipFile(rebuilt) as archive:
        assert {name: archive.read(name) for name in archive.namelist()} == records


def test_missing_storage_cannot_replace_existing_checkpoint(tmp_path):
    _, source, _ = extracted_training_state(tmp_path / 'input')
    (source / 'data/0').unlink()
    destination = tmp_path / 'working/last.pt'
    destination.parent.mkdir()
    destination.write_bytes(b'previous-complete-checkpoint')
    with pytest.raises(RuntimeError):
        rebuild_extracted_checkpoint(source, destination)
    assert destination.read_bytes() == b'previous-complete-checkpoint'
    assert not destination.with_name(destination.name + '.rebuild.tmp').exists()


def test_plain_model_weights_cannot_be_used_as_a_resume_checkpoint(tmp_path):
    source = tmp_path / 'input'
    buffer = io.BytesIO()
    torch.save({'weight': torch.ones(2, 3)}, buffer)
    with zipfile.ZipFile(buffer) as archive:
        archive.extractall(source)
    destination = tmp_path / 'working/last.pt'
    with pytest.raises(ValueError, match='complete geobaseline'):
        rebuild_extracted_checkpoint(source / 'archive', destination)
    assert not destination.exists()


def test_rebuild_refuses_output_inside_input_serialization_tree(tmp_path):
    _, source, _ = extracted_training_state(tmp_path / 'input')
    with pytest.raises(ValueError, match='outside'):
        rebuild_extracted_checkpoint(source, source / 'last.pt')
