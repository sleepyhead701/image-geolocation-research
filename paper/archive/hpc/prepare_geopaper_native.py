"""Create an immutable local HPC bundle. This tool has NO submission capability."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tarfile

ROOT = Path(__file__).resolve().parents[1]
REMOTE = "/datastore/binhvp/DinhThienPhuc"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/geopaper_native_20261125.json")
    p.add_argument("--destination", type=Path, default=ROOT / "artifacts")
    args = p.parse_args()
    args.config = args.config.resolve()
    if not args.config.is_relative_to(ROOT / "configs"):
        raise ValueError("Keep the frozen configuration inside this workspace's configs directory")
    selected_config = json.loads(args.config.read_text(encoding="utf8"))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    name = "geopaper_native_" + stamp
    stage = ROOT / "tmp" / name
    stage.mkdir(parents=True, exist_ok=False)
    baseline = ROOT / "outputs/geoguessr_benchmark_reduced_20261123/Ket_qua_da_kiem_chung.json"
    files = []
    for folder in ("geobaseline", "geofusion"):
        files += sorted((ROOT / folder).glob("*.py"))
    files += sorted((ROOT / "artifacts/streetclip_visual_split_20261110").glob("*"))
    files += [args.config, baseline, ROOT / "GEOPAPER_NATIVE_20261124.md",
              ROOT / "hpc/run_geopaper_native.sh", ROOT / "hpc/setup_geopaper_native.sh",
              ROOT / "hpc/setup_georeasoner_native_remote.py",
              ROOT / "hpc/check_georeasoner_runtime_cpu.py", ROOT / "hpc/run_georeasoner_native.sh",
              ROOT / "scripts/probe_georeasoner_release_cpu.py",
              ROOT / "hpc/environment.sh", ROOT / "tests/test_geopaper_native.py",
              ROOT / "tests/test_geopaper_scoring.py"]
    files += [ROOT/"tests/test_georeasoner_output.py", ROOT/"scripts/audit_georeasoner_releases.py",
              ROOT/"analysis/georeasoner_audit_20261126/adapter_factors_and_metadata.json",
              ROOT/"analysis/georeasoner_audit_20261126/parser_reanalysis.json"]
    files += sorted((ROOT / "analysis/geopaper_native_20261124/primary_sources").glob("*"))
    files += sorted((ROOT / "analysis/geopaper_native_20261124").glob("*.json"))
    files += [ROOT / "scripts/inspect_geopaper_native.py", ROOT / "scripts/build_geopaper_native_config.py",
              ROOT / "scripts/probe_georeasoner_peft_cpu.py", ROOT / "scripts/validate_geopaper_modern_cpu.py"]
    inventory = {x.relative_to(ROOT).as_posix(): hashlib.file_digest(x.open("rb"), "sha256").hexdigest()
                 for x in files if x.is_file()}
    (stage / "source_sha256.json").write_text(json.dumps(inventory, indent=2), encoding="utf8")
    args.destination.mkdir(parents=True, exist_ok=True)
    archive = args.destination / (name + ".tar.gz")
    with tarfile.open(archive, "w:gz") as bundle:
        for file in files:
            if file.is_file():
                bundle.add(file, arcname=file.relative_to(ROOT).as_posix())
        bundle.add(stage / "source_sha256.json", arcname="source_sha256.json")
    receipt = {"archive": str(archive), "archive_sha256": hashlib.file_digest(archive.open("rb"), "sha256").hexdigest(),
        "remote_source": REMOTE + "/projects/" + name, "remote_runs": REMOTE + "/runs/" + name,
        "remote_models": REMOTE + "/models/geopaper_native", "models": list(selected_config["models"]),
        "config_filename": args.config.name,
        "jobs_submitted": 0, "gpu_inference_calls": 0, "uploaded": False,
        "checkpoint_status": "Selected pinned releases inspected; full-weight GPU preflight pending",
        "georeasoner_composition": selected_config["models"].get("georeasoner", {}).get("adapter_loading", "literal_author"),
        "policy": "No automatic downloads, Slurm submissions, or resurrection of cancelled jobs"}
    (args.destination / "geopaper_native_preparation.json").write_text(json.dumps(receipt, indent=2), encoding="utf8")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
