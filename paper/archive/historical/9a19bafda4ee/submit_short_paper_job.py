"""Submit the single approved short run after CPU checks and a server break.

Executed on the login node with the existing Slurm environment loaded.
"""
import argparse
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess


def fields(text):
    return dict(re.findall(r"(?:^| )([A-Za-z][A-Za-z0-9_/]*)=([^ ]*)", text))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    root, source, out = (Path(c[k]).resolve() for k in ("root", "source", "output"))
    assert source.is_relative_to(root) and out.is_relative_to(root)
    policy = json.loads((source / "hpc/resource_policy.json").read_text())
    assert policy["maximum_walltime_hours"] == 20
    assert policy["maximum_concurrent_project_jobs"] == 1
    assert not policy["automatic_dependency_chains"]
    assert not policy["automatic_requeue_or_resubmission"]
    assert not policy["automatic_back_to_back_jobs"]
    assert c["pipeline"] == "streetclip_zeroshot"
    assert c["walltime_hours"] == 20 and c["execution_budget_seconds"] == 18 * 3600
    assert not c["automatic_requeue"] and not c["automatic_next_job"] and c["dependency"] is None
    receipt = root / "logs/streetclip_zeroshot_short_20261207.submission.json"
    with receipt.with_suffix(".lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if receipt.exists():
            print(json.dumps(json.loads(receipt.read_text())))
            return
        hashes = json.loads((source / "snapshot_sha256.json").read_text())
        for name, expected in hashes.items():
            with (source / name).open("rb") as stream:
                assert hashlib.file_digest(stream, "sha256").hexdigest() == expected, name
        tests = ["tests/test_short_paper_job.py", "tests/test_paper_campaign.py", "tests/test_geobench.py"]
        check = subprocess.run([c["python"], "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
                               cwd=source, capture_output=True, text=True, timeout=90)
        (out / "cpu_preflight.txt").write_text(check.stdout + check.stderr)
        if check.returncode:
            raise RuntimeError(check.stdout + check.stderr)
        verify = "from pathlib import Path;from geofusion.geobench_train import verify_split;" + \
                 "from geofusion.short_paper_job import validate;import json;" + \
                 "c=json.loads(Path('short_job.json').read_text());validate(c);" + \
                 "s=verify_split(Path(c['prepared']))[-1];print(json.dumps(s))"
        split = subprocess.run([c["python"], "-c", verify], cwd=source, capture_output=True,
                               text=True, timeout=90)
        if split.returncode:
            raise RuntimeError(split.stdout + split.stderr)
        (out / "split_preflight.json").write_text(split.stdout)
        now = datetime.now()
        earliest = now + timedelta(hours=c["minimum_break_hours"])
        project_jobs = []
        queued = subprocess.check_output(["squeue", "-r", "-u", "binhvp", "-h", "-o", "%i"], text=True)
        for job in queued.split():
            text = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True)
            f = fields(text)
            if not f.get("Command", "").startswith(str(root / "projects") + "/"):
                continue
            project_jobs.append({"job_id": job, "description": text.strip()})
            if f["JobState"] in {"RUNNING", "COMPLETING", "CONFIGURING", "SUSPENDED"}:
                end = datetime.fromisoformat(f["EndTime"])
                earliest = max(earliest, end + timedelta(hours=c["minimum_break_hours"]))
            elif f["JobState"] == "PENDING" and f.get("Reason") != "JobHeldUser":
                raise RuntimeError("Another project job is queued without a hold: " + job)
        # Deliberately no --dependency, array, requeue, or successor job.
        begin = earliest.replace(microsecond=0).isoformat()
        batch = source / "run_short.sbatch"
        batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --gres=gpu:2g.35gb:1
#SBATCH --time=20:00:00
#SBATCH --no-requeue
set -euo pipefail
source {source}/hpc/environment.sh
cd {source}
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1
{c['python']} -m geofusion.short_paper_job --config {source}/short_job.json
""")
        subprocess.run(["bash", "-n", str(batch)], check=True)
        command = ["sbatch", "--parsable", "--no-requeue", "--nice=1000",
                   "--job-name=phuc_streetclip_zs", "--begin=" + begin,
                   "--comment=" + c["name"], "--chdir=" + str(source),
                   f"--output={root}/logs/{c['name']}_%j.out",
                   f"--error={root}/logs/{c['name']}_%j.err", str(batch)]
        trial = subprocess.run([command[0], "--test-only", *command[1:]], capture_output=True, text=True)
        if trial.returncode:
            raise RuntimeError(trial.stdout + trial.stderr)
        submitted = subprocess.run(command, capture_output=True, text=True, check=True)
        job = submitted.stdout.strip().split(";")[0]
        assert job.isdigit(), submitted.stdout
        result = {"name": c["name"], "job_id": job, "pipeline": c["pipeline"],
                  "source": str(source), "output": str(out), "not_before_server_local": begin,
                  "server_local_time": now.astimezone().isoformat(),
                  "minimum_break_hours": c["minimum_break_hours"],
                  "walltime_hours": 20, "execution_budget_hours": 18,
                  "gpu_count": 1, "gpu_type": "2g.35gb", "automatic_next_job": False,
                  "requeue": False, "dependency": None, "test_samples": 7504,
                  "cpu_preflight": check.stdout, "slurm_preflight": trial.stdout + trial.stderr,
                  "project_jobs_before_submission": project_jobs, "submit_command": command,
                  "submitted_at_utc": datetime.now(timezone.utc).isoformat()}
        # Record immediately so a lost SSH reply cannot submit a duplicate.
        receipt.write_text(json.dumps(result, indent=2))
        (out / "submission.json").write_text(json.dumps(result, indent=2))
        description = subprocess.check_output(["scontrol", "show", "job", "-o", job], text=True)
        f = fields(description)
        assert f["Requeue"] == "0" and f["TimeLimit"] == "20:00:00"
        assert f["Dependency"] == "(null)"
        assert f["Command"] == str(batch)
        result["verified_slurm_description"] = description.strip()
        receipt.write_text(json.dumps(result, indent=2))
        (out / "submission.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result))


if __name__ == "__main__":
    main()
