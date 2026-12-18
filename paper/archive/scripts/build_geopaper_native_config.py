"""Build frozen recipes from inspected author sources, without executing them."""
from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geofusion.geopaper_protocol import MANIFEST, RANK_QUESTION


def literal_assign(text, name):
    for node in ast.parse(text).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("Missing author constant: " + name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, default=ROOT / "analysis/geopaper_native_20261124/primary_sources")
    parser.add_argument("--output", type=Path, default=ROOT / "configs/geopaper_native_20261125.json")
    args = parser.parse_args()
    source = args.sources
    audit = json.loads((source.parent / "checkpoint_audit.json").read_text(encoding="utf8"))
    models = audit["models"]

    def asset(key):
        data = json.loads((source / (key + "_hf.json")).read_text(encoding="utf8"))
        if data["sha"] != models[key]["revision"] or data.get("gated"):
            raise ValueError("Checkpoint pin/access changed")
        if key == "georeasoner":
            selected = [f for f in data["siblings"] if f["rfilename"] in {"train_loc.zip", "train_reason.zip"}]
            if len(models[key].get("archives", [])) != 2 or models[key].get("archive_probe_errors"):
                raise ValueError("Both released LoRA archives must be inspected first")
        else:
            selected = [f for f in data["siblings"] if "/" not in f["rfilename"] and (
                f["rfilename"].endswith((".json", ".safetensors", ".bin", ".tiktoken", ".py", ".jinja"))
                or f["rfilename"] == "merges.txt")]
        result = {"repo": data["id"], "revision": data["sha"], "files": selected,
                  "directory": key + "_" + data["sha"][:12]}
        if key == "georeasoner":
            result["archives"] = ["train_reason.zip", "train_loc.zip"]
        if key == "qwen_legacy_base":
            result["reviewed_python_sha256"] = {k: v for k, v in models[key]["assets"].items() if k.endswith(".py")}
            if not result["reviewed_python_sha256"]:
                raise ValueError("No pinned legacy source hashes")
        return result

    geo = (source / "georeasoner__github__GeoReasoner__infer.py").read_text(encoding="utf8")
    prompt = next(ast.literal_eval(value) for n in ast.walk(ast.parse(geo)) if isinstance(n, ast.Dict)
                  for key, value in zip(n.keys, n.values) if isinstance(key, ast.Constant) and key.value == "text")
    gaea = (source / "gaea__github__inference__location_inference.py").read_text(encoding="utf8")
    gaea_preamble = next(ast.literal_eval(node.body[0].value) for node in ast.parse(gaea).body
                         if isinstance(node, ast.FunctionDef) and node.name == "fixed_location_prompt")
    gaea_question = "Where is this image taken? Respond with only the city and country."
    globe = (source / "globe__github__examples__train__grpo__globe__eval.py").read_text(encoding="utf8")
    config = {
        "version": 1, "manifest_sha256": MANIFEST, "test_samples": 7504, "output_labels": 124,
        "supported_test_labels": 111, "ui_mask": True, "no_jobs_submitted": True,
        "scope": "Author-released inference recipes adapted to our fixed masked GeoGuessr test; not a reproduction of original dataset scores",
        "ranking_extension": {"question": RANK_QUESTION, "candidate_count": 124,
            "candidate_names": "fixed dataset spelling", "score": "sum log p(label tokens + end-of-turn)",
            "uses_native_generated_answer": False, "uses_test_labels_or_gps_in_prompt": False,
            "vision_prefills_per_image": 1, "temperature_or_sampling": "none; raw forward probabilities",
            "native_top1_may_differ": True, "not_an_original_paper_method": True},
        "environments": {
            "modern": {"python": "3.12", "required_versions": {"transformers": "4.57.1", "peft": "0.17.1"}},
            "legacy": {"python": "3.11", "required_versions": {"transformers": "4.33.0", "peft": "0.7.1"}},
            "vllm": {"python": "3.12", "required_versions": {"vllm": "0.11.0"}},
        },
        "models": {
            "georeasoner": {"key": "georeasoner", "environment": "legacy", "checkpoint": asset("georeasoner"),
                "base": asset("qwen_legacy_base"), "official_source": models["georeasoner"]["official_source"],
                "recipe": "author_infer_py_two_nested_peft_loads", "prompt": prompt,
                "rank_prompt": RANK_QUESTION, "generation": "unchanged base GenerationConfig: sampling, top_p=0.3, max_new_tokens=512",
                "preflight_gate": "Verify each released adapter immediately after its author-specified load; audit overwrite behaviour without inventing a merge",
                "known_limits": ["Paper does not pin PEFT/base revision or settle whether location weights already contain stage-one knowledge; preserve literal code and report actual composition",
                                 "Flash attention disabled to use the model's native torch attention fallback"]},
            "gaea": {"key": "gaea", "environment": "modern", "checkpoint": asset("gaea"),
                "base": asset("qwen25_base"), "official_source": models["gaea"]["official_source"],
                "recipe": "author_github_location_inference_py", "prompt": gaea_preamble + gaea_question,
                "rank_prompt": gaea_preamble + RANK_QUESTION,
                "processor_overrides": {"min_pixels": 224*224, "max_pixels": 2048*2048},
                "image_message_parameters": {"min_pixel": 224*224, "max_pixel": 2048*2048},
                "generation": {"max_new_tokens": 20, "do_sample": False}, "attention": "flash_attention_2",
                "known_limits": ["Author model-card example is a different recipe (128 tokens, other prompt); not mixed with this GitHub recipe",
                                 "Adapter release does not pin base commit; explicitly pinned here rather than claiming bitwise training reproduction",
                                 "Module-name refactor is bijective, with every released adapter tensor checked after loading"]},
            "globe": {"key": "globe", "environment": "vllm", "checkpoint": asset("globe"),
                "official_source": models["globe"]["official_source"], "recipe": "author_eval_py_PROMPT_COT_openai_api",
                "prompt": literal_assign(globe, "PROMPT_COT"), "system": "You are a helpful assistant.",
                "rank_prompt": RANK_QUESTION, "attention": "sdpa",
                "generation": {"temperature": 0.1, "max_tokens": 512, "frequency_penalty": 0.7, "presence_penalty": 0.7},
                "known_limits": ["Author does not publish the exact server version/settings; vLLM version is explicitly pinned here",
                                 "Author substring country metric is replaced by the shared exact/alias country-classification metrics",
                                 "No 802816-pixel cap is introduced"]},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists() and json.loads(args.output.read_text(encoding="utf8")) != config:
        raise ValueError("Frozen config changed: write a newly named configuration")
    args.output.write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf8")
    print(json.dumps({"config": str(args.output), "models": list(config["models"]), "jobs_submitted": 0}))


if __name__ == "__main__":
    main()
