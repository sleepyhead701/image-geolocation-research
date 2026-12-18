"""Load released Qwen2.5-VL adapters across the native module-name refactor."""
from pathlib import Path


OLD_PREFIX='base_model.model.model.layers.'
NEW_PREFIX='base_model.model.model.language_model.layers.'


def normalize_adapter_state(released,expected):
    """Allow only an explicit, bijective module rename; never guess or drop keys."""
    normalized={};mapping={}
    for key,value in released.items():
        target=key
        if key not in expected and key.startswith(OLD_PREFIX):
            target=NEW_PREFIX+key[len(OLD_PREFIX):]
        if target in normalized:raise ValueError('Adapter key mapping is not bijective')
        if target not in expected or tuple(value.shape)!=tuple(expected[target].shape):
            raise ValueError('Adapter key or shape does not match native architecture: '+key)
        normalized[target]=value;mapping[key]=target
    if set(normalized)!=set(expected):raise ValueError('Released adapter is missing native adapter tensors')
    return normalized,mapping


def load_released_adapter(base,directory):
    import torch
    from peft import PeftConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
    from safetensors.torch import load_file
    from geobaseline.io import file_sha256
    directory=Path(directory)
    config=PeftConfig.from_pretrained(directory,local_files_only=True)
    model=get_peft_model(base,config,autocast_adapter_dtype=False)
    released=load_file(str(directory/'adapter_model.safetensors'))
    expected=get_peft_model_state_dict(model)
    normalized,mapping=normalize_adapter_state(released,expected)
    loaded=set_peft_model_state_dict(model,normalized,adapter_name='default')
    if loaded.unexpected_keys:raise ValueError('Unexpected released adapter parameters')
    restored=get_peft_model_state_dict(model)
    for key,value in normalized.items():
        if not torch.equal(value.to(dtype=restored[key].dtype),restored[key].detach().cpu()):
            raise ValueError('Released adapter tensor did not load exactly: '+key)
    model.eval().requires_grad_(False)
    proof={'adapter_sha256':file_sha256(directory/'adapter_model.safetensors'),
        'released_tensor_count':len(released),'loaded_tensor_count':len(restored),
        'all_values_verified_after_loading':True,'renamed_modules':mapping,
        'rename_policy':'Qwen2.5-VL Transformers refactor: model.layers to model.language_model.layers; tensor values unchanged'}
    return model,proof
