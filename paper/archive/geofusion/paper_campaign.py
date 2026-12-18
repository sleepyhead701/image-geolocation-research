"""Serial, resumable Slurm campaign; a submission is never a completed result."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

MANIFEST = "ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68"


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate(config):
    root = Path(config["root"]).resolve()
    if config["manifest_sha256"] != MANIFEST or config["test_samples"] != 7504:
        raise ValueError("Campaign requires the fixed visual-grouped test")
    if len({t["key"] for t in config["tasks"]}) != len(config["tasks"]):
        raise ValueError("Duplicate pipeline task")
    for name in ("source", "output"):
        if not Path(config[name]).resolve().is_relative_to(root):
            raise ValueError("Campaign path outside the project allocation")
    for task in config["tasks"]:
        if not task["key"].replace("_", "").isalnum():
            raise ValueError("Invalid task identifier")
        if not Path(task["output"]).resolve().is_relative_to(Path(config["output"]).resolve()):
            raise ValueError("Task cannot modify an old output or external directory")
        for command in task["prepare"] + task["evaluate"]:
            if not command or not all(isinstance(x, str) for x in command):
                raise ValueError("Commands must be argument vectors, never shell strings")
    return config


def completed(task):
    """Require test coverage and immutable inputs, not merely a marker file."""
    output = Path(task["output"])
    marker = output / "complete.json"
    if not marker.exists():
        return False
    value = json.loads(marker.read_text(encoding="utf-8"))
    plan = value.get("plan", {})
    if plan.get("preflight_only"):
        raise ValueError("A validation preflight cannot complete the test")
    metrics = value.get("metrics")
    if metrics is None and (output / "metrics.json").exists():
        metrics = json.loads((output / "metrics.json").read_text())
    if metrics is not None:
        if metrics.get("samples") != 7504 or metrics.get("manifest_sha256") != MANIFEST:
            raise ValueError("Completed result has another split or incomplete coverage")
        if metrics.get("preflight_only") or metrics.get("partial"):
            raise ValueError("Partial result cannot complete a pipeline")
        expected = metrics.get("predictions_sha256")
        if expected:
            journal = output / "predictions.jsonl"
            if not journal.exists() or digest(journal) != expected:
                raise ValueError("Completed predictions were changed")
    elif "results" in value:
        results = value["results"]
        if len(results) != 3 or value.get("manifest_sha256") != MANIFEST:
            raise ValueError("Foundation result needs all three seeds")
        if any(r.get("samples") != 7504 for r in results):
            raise ValueError("Incomplete foundation seed")
    else:
        raise ValueError("A completion marker without test evidence is insufficient")
    return True


def execute(command, cwd, log, seconds):
    """Terminate the whole child process group at the allocation deadline."""
    log = Path(log)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("ab", buffering=0) as stream:
        stream.write(("\nCOMMAND " + json.dumps(command) + "\n").encode())
        process = subprocess.Popen(command, cwd=cwd, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=os.name != "nt")
        try:
            return process.wait(timeout=seconds)
        except subprocess.TimeoutExpired:
            if os.name != "nt":
                os.killpg(process.pid, signal.SIGTERM)
            else:
                process.terminate()
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(process.pid, signal.SIGKILL)
                else:
                    process.kill()
                process.wait()
            return 124


def requeue(config, phase):
    job = os.environ.get("SLURM_JOB_ID", "")
    expected = "phuc_papers_" + phase
    if not job.isdigit() or os.environ.get("SLURM_JOB_NAME") != expected:
        raise RuntimeError("Refusing to requeue outside this campaign's own Slurm job")
    save(Path(config["output"]) / (phase + "_requeue.json"),
         {"job_id": job, "phase": phase, "reason": "allocation deadline; resume saved journals"})
    subprocess.run(["scontrol", "requeue", job], check=True)
    raise SystemExit(75)


def run(config, phase, *, command_runner=execute, clock=time.monotonic):
    validate(config)
    output = Path(config["output"])
    state_path = output / (phase + "_status.json")
    state = json.loads(state_path.read_text()) if state_path.exists() else {"tasks": {}}
    state["manifest_sha256"] = MANIFEST
    began = clock()
    deadline = config.get("allocation_budget_seconds", 248400)
    for task in config["tasks"]:
        key = task["key"]
        previous = state["tasks"].get(key, {})
        if previous.get("status") in {"complete", "failed", "blocked_preparation"}:
            if phase != "evaluate" or previous["status"] != "complete" or completed(task):
                continue
        if phase == "evaluate":
            preparation = json.loads((output / "prepare_status.json").read_text())
            if preparation["tasks"].get(key, {}).get("status") != "complete":
                state["tasks"][key] = {"status": "blocked_preparation"}
                save(state_path, state)
                continue
            if completed(task):
                state["tasks"][key] = {"status": "complete", "reused": True}
                save(state_path, state)
                continue
        entry = {"status": "running", "started_at_utc": datetime.now(timezone.utc).isoformat(),
                 "log": str(output / "task_logs" / (key + "_" + phase + ".log"))}
        state["tasks"][key] = entry
        save(state_path, state)
        for command in task[phase]:
            remaining = int(deadline - (clock() - began))
            if remaining < 300:
                requeue(config, phase)
            rc = command_runner(command, task.get("cwd", config["source"]), entry["log"], remaining)
            if rc == 124:
                requeue(config, phase)
            if rc:
                entry.update(status="failed", returncode=rc)
                break
        else:
            try:
                if phase == "evaluate" and not completed(task):
                    raise ValueError("Process exited without full-test results")
                entry["status"] = "complete"
            except Exception as error:
                entry.update(status="failed", error=str(error))
        entry["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        save(state_path, state)
        print(json.dumps({"stage": phase, "task": key, **entry}), flush=True)
    state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
    state["all_requested_tasks_complete"] = all(e["status"] == "complete" for e in state["tasks"].values())
    save(state_path, state)
    # Preparation failures are recorded per pipeline, allowing independent jobs
    # to run. They never result in an all-pipelines-completed marker.
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("prepare", "evaluate"))
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()), args.phase)


if __name__ == "__main__":
    main()
