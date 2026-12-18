"""Check actual released adapter configs with a tiny original Qwen on CPU.

Only synthetic adapter VALUES are used here; released weights stay untouched.
This catches configuration parsing, nested loading, and original-model API
compatibility before scheduling the full released model on a GPU.
"""
from pathlib import Path
import argparse
import copy
import json
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--adapters', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = Path('/datastore/binhvp/DinhThienPhuc').resolve()
    for path in (args.base, args.adapters, args.output):
        assert path.resolve().is_relative_to(root)
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    import peft
    import transformers
    from peft import PeftConfig, PeftModel, get_peft_model
    from transformers import AutoConfig
    from transformers.dynamic_module_utils import get_class_from_dynamic_module
    from geofusion.geopaper_runtime import verify_legacy_adapter
    assert peft.__version__ == '0.7.1'
    torch.manual_seed(406)
    configs = [PeftConfig.from_pretrained(args.adapters/name)
               for name in ('train_reason', 'train_loc')]
    model_class = get_class_from_dynamic_module('modeling_qwen.QWenLMHeadModel',
                                               str(args.base), local_files_only=True)
    config = AutoConfig.from_pretrained(args.base, trust_remote_code=True, local_files_only=True)
    for key, value in dict(vocab_size=512, hidden_size=128, intermediate_size=256,
                           num_hidden_layers=1, num_attention_heads=2, kv_channels=64,
                           max_position_embeddings=128, seq_length=128,
                           fp32=True, fp16=False, bf16=False, use_flash_attn=False).items():
        setattr(config, key, value)
    config.visual = dict(config.visual, layers=1, heads=2, width=128, output_dim=128,
                         mlp_ratio=2, image_size=28, n_queries=4, image_start_id=450)
    def base():
        return model_class(copy.deepcopy(config)).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    directories = []
    for name, adapter_config, value in zip(('reason', 'location'), configs, (.00125, .00375)):
        model = get_peft_model(base(), copy.deepcopy(adapter_config))
        with torch.no_grad():
            for key, tensor in model.named_parameters():
                if 'lora_' in key:
                    tensor.fill_(value)
        directory = args.output/name
        model.save_pretrained(directory, safe_serialization=True)
        # Retain the ORIGINAL config bytes, including newer optional fields,
        # so the synthetic load cannot hide a release-reader incompatibility.
        (directory/'adapter_config.json').write_bytes(
            (args.adapters/('train_reason' if name=='reason' else 'train_loc')/'adapter_config.json').read_bytes())
        directories.append(directory)
    model = PeftModel.from_pretrained(base(), directories[0])
    reason = verify_legacy_adapter(model, directories[0])
    model = PeftModel.from_pretrained(model, directories[1])
    location = verify_legacy_adapter(model, directories[1], restore_wrapper_prefix=True)
    model.eval().requires_grad_(False)
    with torch.inference_mode():
        output = model(input_ids=torch.tensor([[1, 2, 3]]), use_cache=True, return_dict=True)
    assert output.logits.shape == (1, 3, 512) and torch.isfinite(output.logits).all()
    report = {'cpu_only': True, 'actual_release_configs_parsed': 2,
              'original_qwen_tiny_model': True, 'uses_real_released_weights': False,
              'reasoning_load': reason, 'location_load': location,
              'finite_forward': True, 'peft': peft.__version__,
              'transformers': transformers.__version__, 'torch': torch.__version__,
              'full_released_gpu_preflight_still_required': True}
    (args.output/'passed.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
