"""CPU preparation for the isolated paper campaign, without shared-env upgrades."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys


def environment(root, kind):
    import fcntl
    base = root / "envs/foundation_v3/bin/python"
    env = root / "envs" / ("papers_20261207_" + kind)
    py = env / "bin/python"
    marker = env / "campaign_setup.json"
    with (root / "tmp" / ("papers_20261207_" + kind + ".lock")).open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if marker.exists():
            return
        if not py.exists():
            subprocess.run([str(base), "-m", "venv", str(env)], check=True)
        if kind == "vllm":
            # Complete isolation is necessary: vLLM 0.8.5 requires its own
            # PyTorch build. Never install it into an existing training env.
            subprocess.run([str(py), "-m", "pip", "install", "vllm==0.8.5"], check=True)
            check = "import importlib.metadata as m; assert m.version('vllm')=='0.8.5'; print(m.version('torch'))"
        else:
            paths = json.loads(subprocess.check_output([str(base), "-c",
                "import sys,json; print(json.dumps([p for p in sys.path if p.endswith('site-packages')]))"], text=True))
            site = Path(subprocess.check_output([str(py), "-c",
                "import sysconfig; print(sysconfig.get_paths()['purelib'])"], text=True).strip())
            (site / "z_foundation_packages.pth").write_text("\n".join(paths) + "\n")
            packages = ["qwen-vl-utils==0.0.14", "av==16.0.1", "peft==0.17.1", "accelerate==1.11.0",
                        "psutil==7.1.0", "sentencepiece==0.2.1", "einops==0.8.1", "shapely==2.1.2",
                        "geoopt==0.5.1", "torchdiffeq==0.2.5", "timm==0.9.16", "pandas==2.3.3",
                        "python-dateutil==2.9.0.post0", "pytz==2025.2", "tzdata==2025.2", "six==1.17.0",
                        "hydra-core==1.3.2", "omegaconf==2.3.0", "antlr4-python3-runtime==4.9.3",
                        "diffusers==0.35.1", "ftfy==6.3.1"]
            subprocess.run([str(py), "-m", "pip", "install", "--no-deps", *packages], check=True)
            check = ("import torch,transformers,qwen_vl_utils,peft,shapely,geoopt,torchdiffeq,hydra,diffusers,timm,pandas; "
                     "print(torch.__version__,transformers.__version__,peft.__version__)")
        proof = subprocess.check_output([str(py), "-c", check], text=True)
        marker.write_text(json.dumps({"kind": kind, "python": str(py), "import_proof": proof,
                                      "existing_environments_modified": False}, indent=2))


def copy_resume(source, output):
    output.mkdir(parents=True, exist_ok=True)
    proof = {}
    for name in ("plan.json", "predictions.jsonl"):
        original = source / name
        destination = output / name
        if not original.is_file():
            raise ValueError("Missing resumable input " + str(original))
        sha = hashlib.file_digest(original.open("rb"), "sha256").hexdigest()
        if not destination.exists():
            shutil.copy2(original, destination)
        proof[name] = {"source": str(original), "sha256": sha, "source_unchanged": True}
    (output / "resume_provenance.json").write_text(json.dumps(proof, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("modern", "vllm", "copy-resume"))
    p.add_argument("--root", type=Path, default=Path("/datastore/binhvp/DinhThienPhuc"))
    p.add_argument("--source", type=Path)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.action == "copy-resume":
        if not a.output.resolve().is_relative_to(a.root.resolve()):
            raise ValueError("Output outside the allocated root")
        copy_resume(a.source, a.output)
    else:
        environment(a.root, a.action)


if __name__ == "__main__":
    main()
