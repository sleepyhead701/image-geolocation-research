"""Refresh public metadata only. Never loads weights, runs inference or submits jobs."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from geofusion.geopaper_assets import get, inspect_archive

HF = {"georeasoner": "ling1996/GeoReasoner_Models", "gaea": "ucf-crcv/GAEA-7B",
      "globe": "globe-project/GLOBE-Qwen2.5VL-7B",
      "qwen_legacy_base": "Qwen/Qwen-VL-Chat", "qwen25_base": "Qwen/Qwen2.5-VL-7B-Instruct"}
GH = {"georeasoner": "lingli1996/GeoReasoner", "gaea": "ucf-crcv/GAEA", "globe": "lingli1996/GLOBE"}
SOURCE_FILES = {
    "georeasoner": ["README.md", "GeoReasoner/infer.py"],
    "gaea": ["README.md", "inference/location_inference.py"],
    "globe": ["README.md", "examples/train/grpo/globe/eval.py"],
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "analysis/geopaper_native_20261124/primary_sources")
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    result = {"metadata_only": True, "new_jobs_submitted": 0, "model_inference_calls": 0, "models": {}}
    for key, repo in HF.items():
        meta = json.loads(get("https://huggingface.co/api/models/" + repo + "?blobs=true"))
        (out / (key + "_hf.json")).write_text(json.dumps(meta, indent=2), encoding="utf8")
        revision = meta["sha"]
        model = {"repo": repo, "revision": revision, "gated": meta.get("gated"), "assets": {}}
        for entry in meta["siblings"]:
            name = entry["rfilename"]
            if name.endswith(".zip") and key == "georeasoner":
                try:
                    value = inspect_archive(repo, revision, entry)
                    (out / (key + "__" + name + "_inventory.json")).write_text(json.dumps(value, indent=2), encoding="utf8")
                    model.setdefault("archives", []).append(value)
                except Exception as exc:
                    model.setdefault("archive_probe_errors", []).append({"archive": name, "error": str(exc)})
            if (name.endswith((".json", ".py", ".md", ".jinja")) and "/" not in name
                    and (entry.get("size") or 0) < 1500000):
                raw = get(f"https://huggingface.co/{repo}/resolve/{revision}/{name}")
                if name.endswith(".py"):
                    ast.parse(raw.decode("utf8"))
                dest = out / (key + "__hf__" + name)
                dest.write_bytes(raw)
                model["assets"][name] = hashlib.sha256(raw).hexdigest()
        result["models"][key] = model
        print(json.dumps({"checked": key, "revision": revision}), flush=True)
    for key, repo in GH.items():
        meta = json.loads(get("https://api.github.com/repos/" + repo))
        tree = json.loads(get("https://api.github.com/repos/" + repo + "/git/trees/" + meta["default_branch"] + "?recursive=1"))
        (out / (key + "_github.json")).write_text(json.dumps({"repo": repo, "metadata": meta, "tree": tree}, indent=2), encoding="utf8")
        result["models"][key]["official_source"] = {"repo": repo, "revision": tree["sha"], "files": {}}
        for name in SOURCE_FILES[key]:
            raw = get(f"https://raw.githubusercontent.com/{repo}/{tree['sha']}/{name}")
            (out / (key + "__github__" + name.replace("/", "__"))).write_bytes(raw)
            result["models"][key]["official_source"]["files"][name] = hashlib.sha256(raw).hexdigest()
    (out.parent / "checkpoint_audit.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    main()
