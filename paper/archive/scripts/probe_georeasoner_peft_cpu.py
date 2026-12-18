"""Test the author's nested adapter-loading pattern on a tiny CPU-only model."""
import os
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["HF_HOME"] = str(ROOT / "tmp/geopaper_cpu_hf")
os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import transformers
import peft
from transformers import GPT2Config, GPT2LMHeadModel
from peft import LoraConfig, get_peft_model, PeftModel
from geofusion.geopaper_runtime import verify_legacy_adapter


def main():
    temporary = ROOT / "tmp/geopaper_cpu_validation/adapters"
    config = GPT2Config(n_layer=1, n_embd=8, n_head=2, vocab_size=32, n_positions=32)
    def base():
        return GPT2LMHeadModel(config)
    directories = []
    for name, value in (("reason", .125), ("location", .375)):
        model = get_peft_model(base(), LoraConfig(r=2, lora_alpha=16,
            target_modules=["c_attn"], task_type="CAUSAL_LM"))
        with torch.no_grad():
            for n, p in model.named_parameters():
                if "lora_" in n:
                    p.fill_(value)
        directory = temporary / name
        model.save_pretrained(directory, safe_serialization=True)
        directories.append(directory)
    model = PeftModel.from_pretrained(base(), directories[0])
    reason_proof = verify_legacy_adapter(model, directories[0])
    original = {id(p): p.detach().clone() for n, p in model.named_parameters() if "lora_" in n}
    model = PeftModel.from_pretrained(model, directories[1])
    try:
        verify_legacy_adapter(model, directories[1])
        original_location_load_passed = True
    except ValueError:
        original_location_load_passed = False
    location_proof = verify_legacy_adapter(model, directories[1], restore_wrapper_prefix=True)
    after = {id(p): p for n, p in model.named_parameters() if "lora_" in n}
    preserved = sum(i in after and torch.equal(value, after[i]) for i, value in original.items())
    report = {"cpu_only": True, "uses_real_georeasoner_weights": False,
        "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
        "reasoning_lora_tensors_before": len(original), "reasoning_tensors_unchanged_after_second_load": preserved,
        "total_lora_tensors_after": len(after),
        "reasoning_checkpoint_verified_before_second_load": reason_proof,
        "location_checkpoint_verified_after_second_load": location_proof,
        "unmodified_nested_location_load_passed": original_location_load_passed,
        "author_pattern": "PeftModel.from_pretrained(base, reason); PeftModel.from_pretrained(model, location)",
        "limitation": "A tiny model isolates PEFT composition semantics; this is not inference with the released GeoReasoner checkpoint",
        "full_model_preflight_still_required": True}
    report["composition_preserved_both"] = preserved == len(original) and len(after) >= 2 * len(original)
    dest = ROOT / "analysis/geopaper_native_20261124/georeasoner_composition_cpu_probe.json"
    dest.write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
