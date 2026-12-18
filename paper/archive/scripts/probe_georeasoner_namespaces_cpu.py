"""Regression for the extra wrapper prefix actually present in train_loc."""
from pathlib import Path
import argparse
import copy
import json
import os
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    root = Path('/datastore/binhvp/DinhThienPhuc').resolve()
    assert args.source.resolve().is_relative_to(root/'projects')
    assert args.output.resolve().is_relative_to(root/'runs')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.path.insert(0, str(args.source))
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import GPT2Config, GPT2LMHeadModel
    from safetensors.torch import load_file, save_file
    from geofusion.geopaper_runtime import load_stacked_georeasoner, verify_legacy_adapter, GeoReasonerHF
    torch.manual_seed(406)
    base = GPT2LMHeadModel(GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=32, n_positions=32)).eval()
    args.output.mkdir(parents=True, exist_ok=False)
    paths = []
    for name, value in (('reason', .125), ('location', .375)):
        model = get_peft_model(copy.deepcopy(base), LoraConfig(r=2, lora_alpha=16,
            target_modules=['c_attn'], task_type='CAUSAL_LM'))
        with torch.no_grad():
            for key, tensor in model.named_parameters():
                if 'lora_' in key:
                    tensor.fill_(value)
        path = args.output/name
        model.save_pretrained(path, safe_serialization=True)
        if name == 'location':
            file = path/'adapter_model.safetensors'
            state = load_file(str(file))
            save_file({'base_model.model.' + k: v for k, v in state.items()}, str(file))
        paths.append(path)
    stacked, proof = load_stacked_georeasoner(copy.deepcopy(base), *paths)
    assert proof['both_simultaneously_preserved']
    assert proof['location_load']['wrapper_prefix_compatibility_mapping']
    literal, old = GeoReasonerHF._literal_adapters(copy.deepcopy(base), *paths)
    solo = PeftModel.from_pretrained(copy.deepcopy(base), paths[1])
    verify_legacy_adapter(solo, paths[1], restore_wrapper_prefix=True)
    literal.eval(); solo.eval()
    ids = torch.tensor([[1, 2, 3]])
    with torch.inference_mode():
        error = float((literal(input_ids=ids).logits - solo(input_ids=ids).logits).abs().max())
    assert error <= 1e-6
    report = {'cpu_only': True, 'synthetic_weights': True,
              'uses_released_extra_wrapper_namespace': True,
              'stacked_loading_proof': proof, 'literal_control_proof': old,
              'literal_equals_location_only_max_abs_error': error,
              'full_released_gpu_preflight_still_required': True}
    (args.output/'passed.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({'namespace_probe_passed': True, 'literal_equals_location_only_max_abs_error': error,
                      'both_adapters_preserved': proof['both_simultaneously_preserved']}))


if __name__ == '__main__':
    main()
