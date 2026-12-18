"""Deploy one requested StreetCLIP zero-shot run, capped at 20 hours."""
from datetime import datetime
import json
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def main():
    receipt_path = ROOT / "artifacts/streetclip_zeroshot_short_20261207_deployment.json"
    if receipt_path.exists():
        print(receipt_path.read_text(encoding="utf-8"))
        return
    # Recover an earlier submission if its SSH reply was lost.
    prior = remote_python(f"""
from pathlib import Path
import json
p=Path({REMOTE_ROOT!r})/'logs/streetclip_zeroshot_short_20261207.submission.json'
print(json.dumps(json.loads(p.read_text()) if p.exists() else {{}}))
""")
    if prior:
        receipt_path.write_text(json.dumps(prior, indent=2), encoding="utf-8")
        print(json.dumps(prior, indent=2))
        return
    name = "streetclip_zeroshot_short_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    source = f"{REMOTE_ROOT}/projects/{name}"
    output = f"{REMOTE_ROOT}/runs/{name}"
    config = {"name": name, "root": REMOTE_ROOT, "source": source, "output": output,
              "python": f"{REMOTE_ROOT}/envs/foundation_v3/bin/python",
              "pipeline": "streetclip_zeroshot", "models_root": f"{REMOTE_ROOT}/models/foundation_v3",
              "prepared": source + "/artifacts/streetclip_visual_split_20261110",
              "data_root": f"{REMOTE_ROOT}/data/compressed_dataset", "test_samples": 7504,
              "manifest_sha256": "ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68",
              "walltime_hours": 20, "execution_budget_seconds": 18 * 3600,
              "admission_budget_hours": 18, "minimum_break_hours": 4,
              "automatic_requeue": False, "automatic_next_job": False, "dependency": None,
              "runtime_admission": "64 fixed validation images; 8x extrapolated full-test time plus 30 minutes",
              "protocol": "Pinned released StreetCLIP, native 336px center crop, masked UI, 124 country text prompts; no training",
              "reason_selected": "Missing baseline; existing encoder benchmark supports completion far below 20 hours",
              "excluded": {"qwen2": "Measured 16.85 seconds/image; remaining test requires over 33 hours"}}
    stage = ROOT / "tmp" / name
    stage.mkdir(parents=True)
    (stage / "short_job.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    inventory = {}
    for folder in ("geobaseline", "geofusion"):
        for path in (ROOT / folder).glob("*.py"):
            inventory[path.relative_to(ROOT).as_posix()] = path
    for path in (ROOT / "artifacts/streetclip_visual_split_20261110").glob("*"):
        if path.is_file():
            inventory[path.relative_to(ROOT).as_posix()] = path
    for relative in ("hpc/resource_policy.json", "hpc/environment.sh", "hpc/submit_short_paper_job.py",
                     "tests/test_short_paper_job.py", "tests/test_paper_campaign.py", "tests/test_geobench.py",
                     "output/analysis/streetclip_extensions_20261112/resolution672/benchmark.json",
                     "outputs/paper_pipeline_survey_20261207/streetclip_runtime_evidence.json",
                     "outputs/paper_pipeline_survey_20261207/qwen2_runtime_evidence.json"):
        inventory[relative] = ROOT / relative
    inventory["short_job.json"] = stage / "short_job.json"
    hashes = {key: digest(path) for key, path in inventory.items()}
    archive = stage / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for key, path in inventory.items():
            tar.add(path, arcname=key, recursive=False)
    uploaded = upload(archive, f"{REMOTE_ROOT}/tmp/{name}.tar.gz")
    result = remote_python(f"""
from pathlib import Path
import hashlib,json,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();source=Path({source!r});output=Path({output!r})
assert source.resolve().is_relative_to(root) and output.resolve().is_relative_to(root)
source.mkdir();output.mkdir()
expected={hashes!r}
with tarfile.open({uploaded['path']!r}) as tar:
 assert {{m.name for m in tar.getmembers()}}==set(expected)
 assert all(m.isfile() and (source/m.name).resolve().is_relative_to(source) for m in tar.getmembers())
 tar.extractall(source,filter='data')
for name,sha in expected.items():
 with (source/name).open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==sha,name
(source/'snapshot_sha256.json').write_text(json.dumps(expected,indent=2))
run=subprocess.run(['python3',str(source/'hpc/submit_short_paper_job.py'),'--config',str(source/'short_job.json')],
 capture_output=True,text=True,timeout=240)
if run.returncode:raise RuntimeError(run.stdout+run.stderr)
print(run.stdout.strip().splitlines()[-1])
""", timeout=300)
    result["source_archive_sha256"] = uploaded["sha256"]
    receipt_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "outputs/paper_pipeline_survey_20261207/short_job.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
