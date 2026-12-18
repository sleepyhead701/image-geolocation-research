"""One bounded pipeline in one allocation, with no chaining or self-requeue."""
from datetime import datetime, timezone
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import time

from .paper_campaign import MANIFEST, completed, execute, save


def validate(config):
    root = Path(config["root"]).resolve()
    if config["pipeline"] != "streetclip_zeroshot":
        raise ValueError("This short job is restricted to one audited pipeline")
    if not 0 < config["walltime_hours"] <= 20:
        raise ValueError("Walltime must be at most 20 hours")
    if not 0 < config["execution_budget_seconds"] <= config["walltime_hours"] * 3600 - 600:
        raise ValueError("Execution budget must stop before the allocation deadline")
    if config["automatic_requeue"] or config["automatic_next_job"] or config["dependency"]:
        raise ValueError("No automatic requeue, next job or dependency chain")
    if not 0 < config["admission_budget_hours"] <= 18:
        raise ValueError("Keep two hours of margin below the 20-hour ceiling")
    if config["manifest_sha256"] != MANIFEST:
        raise ValueError("Use the fixed benchmark split")
    for name in ("source", "output", "data_root", "prepared", "models_root"):
        if not Path(config[name]).resolve().is_relative_to(root):
            raise ValueError("Path outside the project's allocated directory")
    return config


def project_conflicts(job_texts, root, own_id):
    """Check command paths, since the Slurm account is shared with others."""
    conflicts = []
    prefix = str(root).replace("\\", "/").rstrip("/") + "/projects/"
    for text in job_texts:
        fields = dict(re.findall(r"(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)", text))
        if fields.get("JobId") == own_id:
            continue
        if fields.get("JobState") in {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"} and fields.get("Command", "").replace("\\", "/").startswith(prefix):
            conflicts.append({"job_id": fields["JobId"], "name": fields.get("JobName"),
                              "state": fields["JobState"], "command": fields["Command"]})
    return conflicts


def run(config):
    validate(config)
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "short_job_status.json"
    status = {"pipeline": config["pipeline"], "job_id": os.environ.get("SLURM_JOB_ID"),
              "started_at_utc": datetime.now(timezone.utc).isoformat(),
              "auto_requeue": False, "automatic_next_job": False}
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit() or os.environ.get("SLURM_JOB_NAME") != "phuc_streetclip_zs":
        raise RuntimeError("Run only inside this job's Slurm allocation")
    active = subprocess.check_output(["squeue", "-u", "binhvp", "-h", "-t", "R,CG,CF,S", "-o", "%i"], text=True)
    descriptions = [subprocess.check_output(["scontrol", "show", "job", "-o", x], text=True)
                    for x in active.split() if x != job]
    conflicts = project_conflicts(descriptions, config["root"], job)
    if conflicts:
        status.update(state="stopped_project_conflict", conflicting_jobs=conflicts)
        save(status_path, status)
        print(json.dumps(status), flush=True)
        return
    began = time.monotonic()
    py = config["python"]
    models = config["models_root"]
    args = ["--models-root", models, "--prepared", config["prepared"],
            "--data-root", config["data_root"]]
    steps = [
        ("prepare", [py, "-m", "geofusion.geobench_foundation", "download",
                     "--encoder", "streetclip", "--models-root", models]),
        ("validation_timing", [py, "-m", "geofusion.streetclip_zeroshot_probe",
                              *args, "--output", str(out / "validation_timing.json")]),
        ("evaluate", [py, "-m", "geofusion.geobench_foundation", "evaluate",
                      "--encoder", "streetclip", *args, "--output", str(out / "test")]),
    ]
    for stage, command in steps:
        remaining = config["execution_budget_seconds"] - (time.monotonic() - began)
        if stage == "evaluate":
            timing = json.loads((out / "validation_timing.json").read_text())
            projected = timing["projected_test_seconds_with_8x_safety_and_30min_overhead"]
            if projected > min(remaining, config["admission_budget_hours"] * 3600):
                status.update(state="stopped_runtime_estimate", timing=timing, remaining_seconds=remaining)
                save(status_path, status)
                print(json.dumps(status), flush=True)
                return
        if remaining < 300:
            status.update(state="stopped_time_budget")
            save(status_path, status)
            return
        status.update(state="running", stage=stage)
        save(status_path, status)
        stage_budget = min(remaining, 900) if stage != "evaluate" else remaining
        code = execute(command, config["source"], out / (stage + ".log"), stage_budget)
        if code:
            status.update(state="stopped_time_budget" if code == 124 else "failed", returncode=code)
            save(status_path, status)
            raise SystemExit(1)
    if not completed({"output": str(out / "test")}):
        raise ValueError("Do not mark partial predictions as completed")
    status.update(state="complete", finished_at_utc=datetime.now(timezone.utc).isoformat(),
                  metrics=str(out / "test/metrics.json"), elapsed_seconds=time.monotonic() - began)
    save(status_path, status)
    print(json.dumps(status), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    a = p.parse_args()
    run(json.loads(a.config.read_text()))


if __name__ == "__main__":
    main()
