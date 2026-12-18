"""Validate actual Qwen2.5-VL KV math and released GAEA tensor shapes on CPU.

Uses a tiny RANDOM model for numeric parity and a META-device full-size model
for shape matching. No released full model weights or user images are loaded.
"""
import os
from pathlib import Path
import sys
import json
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HOME"] = str(ROOT / "tmp/geopaper_modern_cpu_hf")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["USE_TF"] = "0"
os.environ["USE_FLAX"] = "0"
import torch
import transformers
import peft
from transformers import Qwen2_5_VLConfig, Qwen2_5_VLForConditionalGeneration
from accelerate import init_empty_weights
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
from geofusion.geopaper_scoring import score_trie
from geofusion.geobench_peft import normalize_adapter_state


def main():
    assert transformers.__version__ == "4.57.1" and peft.__version__ == "0.17.1"
    torch.set_num_threads(2)
    torch.manual_seed(406)
    config = Qwen2_5_VLConfig(
        text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64,
            "num_hidden_layers": 1, "num_attention_heads": 4, "num_key_value_heads": 2,
            "max_position_embeddings": 128, "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]}},
        vision_config={"depth": 1, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4,
            "in_channels": 3, "patch_size": 2, "spatial_merge_size": 2, "temporal_patch_size": 2,
            "window_size": 8, "out_hidden_size": 32, "fullatt_block_indexes": [0]},
        image_token_id=60, vision_start_token_id=61, vision_end_token_id=62)
    model = Qwen2_5_VLForConditionalGeneration(config).eval()
    ids = torch.tensor([[4, 61, 60, 60, 60, 60, 62, 5]])
    visual = {"pixel_values": torch.randn(16, 24), "image_grid_thw": torch.tensor([[1, 4, 4]])}
    candidates = [[7, 9], [7, 8, 9], [10, 9]]
    with torch.inference_mode():
        prefill = model(input_ids=ids, attention_mask=torch.ones_like(ids), **visual,
                        use_cache=True, return_dict=True, logits_to_keep=1)
        def advance(token, cache, parent):
            out = model(input_ids=torch.tensor([[token]]), past_key_values=cache,
                attention_mask=torch.ones((1, parent+1), dtype=torch.long),
                cache_position=torch.tensor([parent]), use_cache=True, return_dict=True, logits_to_keep=1)
            return out.logits[0, -1], out.past_key_values
        cached, details = score_trie(candidates, prefill.logits[0, -1], prefill.past_key_values, ids.shape[1], advance)
        reference = []
        for sequence in candidates:
            full = torch.cat([ids, torch.tensor([sequence])], 1)
            out = model(input_ids=full, attention_mask=torch.ones_like(full), **visual,
                        use_cache=False, return_dict=True, logits_to_keep=len(sequence)+1)
            logits = out.logits[0, :len(sequence)].float().log_softmax(-1)
            reference.append(float(logits.gather(1, torch.tensor(sequence)[:, None]).sum()))
    error = max(abs(a-b) for a, b in zip(cached, reference))
    assert error < 1e-5, (cached, reference)
    source = ROOT / "analysis/geopaper_native_20261124/primary_sources"
    base_config = Qwen2_5_VLConfig.from_dict(json.loads((source / "qwen25_base__hf__config.json").read_text()))
    adapter_config = json.loads((source / "gaea__hf__adapter_config.json").read_text())
    header = json.loads((source / "gaea_safetensors_header.json").read_text())
    with init_empty_weights():
        full = Qwen2_5_VLForConditionalGeneration(base_config)
        full = get_peft_model(full, LoraConfig(**adapter_config), autocast_adapter_dtype=False)
        expected = get_peft_model_state_dict(full)
    released = {k: SimpleNamespace(shape=tuple(v["shape"])) for k, v in header.items() if k != "__metadata__"}
    _, mapping = normalize_adapter_state(released, expected)
    result = {"cpu_only": True, "transformers": transformers.__version__, "peft": peft.__version__,
        "released_full_weights_loaded": False, "gpu_calls": 0, "user_images_used": 0,
        "qwen25_tiny_random_model": {"cached_scores": cached, "reference_scores": reference,
            "max_absolute_error": error, "passed": True, **details},
        "gaea_meta_model": {"released_tensors": len(released), "expected_tensors": len(expected),
            "all_keys_and_shapes_match": True, "renamed_modules": sum(k != v for k, v in mapping.items())},
        "full_checkpoint_gpu_preflight_still_required": True}
    dest = source.parent / "modern_cpu_validation.json"
    dest.write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
