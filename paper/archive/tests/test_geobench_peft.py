from types import SimpleNamespace as Shape
import pytest
from geofusion.geobench_peft import normalize_adapter_state,OLD_PREFIX,NEW_PREFIX


def test_refactor_renames_every_key_without_altering_any_tensor():
    value=Shape(shape=(16,3584))
    original=OLD_PREFIX+'0.self_attn.q_proj.lora_A.weight'
    renamed=NEW_PREFIX+'0.self_attn.q_proj.lora_A.weight'
    result,mapping=normalize_adapter_state({original:value},{renamed:Shape(shape=(16,3584))})
    assert result[renamed] is value and mapping=={original:renamed}


def test_native_keys_are_kept():
    value=Shape(shape=(3,4));name=NEW_PREFIX+'0.test'
    assert normalize_adapter_state({name:value},{name:value})[0][name] is value


def test_unknown_shape_missing_or_colliding_tensors_are_rejected():
    a=OLD_PREFIX+'0.test';b=NEW_PREFIX+'0.test';v=Shape(shape=(3,4))
    with pytest.raises(ValueError):normalize_adapter_state({a:v},{b:Shape(shape=(3,5))})
    with pytest.raises(ValueError):normalize_adapter_state({a:v},{b:v,'missing':v})
    with pytest.raises(ValueError):normalize_adapter_state({a:v,b:v},{b:v})
    with pytest.raises(ValueError):normalize_adapter_state({'unknown':v},{b:v})
