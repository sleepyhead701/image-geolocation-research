"""Publish the audited missing-pipeline campaign and queue two serial stages."""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import tarfile

from deploy_gated_v2 import ROOT, REMOTE_ROOT, digest, remote_python, upload


def build(name):
    source = f"{REMOTE_ROOT}/projects/{name}"
    output = f"{REMOTE_ROOT}/runs/{name}"
    base = f"{REMOTE_ROOT}/envs/foundation_v3/bin/python"
    modern = f"{REMOTE_ROOT}/envs/papers_20261207_modern/bin/python"
    vllm = f"{REMOTE_ROOT}/envs/papers_20261207_vllm/bin/python"
    legacy = f"{REMOTE_ROOT}/envs/geobench_internvl245/bin/python"
    models = f"{REMOTE_ROOT}/models/geobench"
    native_models = f"{REMOTE_ROOT}/models/papers_20261207"
    prepared = source + "/artifacts/streetclip_visual_split_20261110"
    data = REMOTE_ROOT + "/data/compressed_dataset"
    inputs = json.loads((ROOT / "outputs/paper_pipeline_survey_20261207/runtime_and_specs.json").read_text())
    source_inventory = json.loads((ROOT / "analysis/paper_sources_20261207/source_inventory.json").read_text())
    specs = {}
    tasks = []
    setup = source + "/hpc/prepare_paper_campaign.py"
    def task(key, preparation, evaluation, *, cwd=source, protocol=None):
        tasks.append({"key": key, "output": output + "/" + key, "cwd": cwd,
                      "prepare": preparation, "evaluate": evaluation, "protocol": protocol})
    def vlm(key, repo_source, runtime=base):
        spec = inputs[repo_source]["specs"][key]
        specs[key] = spec
        specpath = source + "/campaign_specs/" + key + ".json"
        modeldir = models + "/" + key + "_" + spec["revision"][:12]
        prefix = [runtime, "-m", "geofusion.geobench_vlm"]
        args = ["--spec", specpath, "--model-dir", modeldir]
        evaluate = []
        for suffix, preflight in (("_validation", True), ("", False)):
            command = prefix + ["evaluate"] + args + ["--prepared", prepared, "--data-root", data,
                "--output", output + "/" + key + suffix]
            if preflight:
                command.append("--preflight-only")
            evaluate.append(command)
        task(key, [[base, "-m", "geofusion.geobench_vlm", "download", *args]], evaluate,
             protocol="Matched 7504 masked test; native weights/processors, shared country Top-5 prompt; not full raw-paper reproduction")
    # Preserve the already committed 414 Qwen2B predictions in a NEW run.
    oldsource = REMOTE_ROOT + "/projects/geobench_vlm_20261121_143652"
    oldoutput = REMOTE_ROOT + "/runs/geobench_vlm_20261121_143652/qwen2"
    spec = inputs["geobench_vlm_20261121_143652"]["specs"]["qwen2"]
    qargs = ["--spec", oldsource + "/benchmark_specs/qwen2.json", "--model-dir", models + "/qwen2_" + spec["revision"][:12]]
    task("qwen2_resume", [[base, setup, "copy-resume", "--source", oldoutput,
                            "--output", output + "/qwen2_resume"],
                           [base, "-m", "geofusion.geobench_vlm", "download", *qargs]],
         [[base, "-m", "geofusion.geobench_vlm", "evaluate", *qargs, "--prepared", prepared,
           "--data-root", data, "--output", output + "/qwen2_resume"]], cwd=oldsource,
         protocol="Exact old recipe and journal fingerprint; resume 414/7504 in a new output")
    for key in ("llava_vicuna", "llava_llama3"):
        vlm(key, "geobench_vlm_20261121_143652")
    for key in ("internvl1", "internvl4", "internvl8"):
        vlm(key, "geobench_vlm_20261121_143954", legacy)
    for encoder in ("streetclip", "siglip2", "dinov2"):
        key = encoder + ("_zeroshot" if encoder == "streetclip" else "_matched_probe")
        args = ["--encoder", encoder, "--models-root", REMOTE_ROOT + "/models/foundation_v3"]
        task(key, [[base, "-m", "geofusion.geobench_foundation", "download", *args]],
             [[base, "-m", "geofusion.geobench_foundation", "evaluate", *args, "--prepared", prepared,
               "--data-root", data, "--output", output + "/" + key]],
             protocol="Country-text zero shot" if encoder == "streetclip" else
                      "Frozen encoder; 2 heads x 3 seeds on new split; validation selects head before test")
    for spec in json.loads((ROOT / "artifacts/geobench_gps_deployment.json").read_text())["specs"]:
        key = spec["key"]
        specs[key] = spec
        args = ["--spec", source + "/campaign_specs/" + key + ".json", "--official",
                REMOTE_ROOT + "/third_party/geobench_" + key + "_" + spec["official_revision"][:12],
                "--weights", models + "/" + key + "_" + spec["weights"]["revision"][:12]]
        task(key, [[base, setup, "modern"], [modern, "-m", "geofusion.geobench_gps", "download", *args]],
             [[modern, "-m", "geofusion.geobench_gps", "evaluate", *args, "--prepared", prepared,
               "--data-root", data, "--geometry", source + "/campaign_specs/countries.geojson",
               "--streetclip", REMOTE_ROOT + "/models/foundation_v3/streetclip_e3561ba2ad9b",
               "--output", output + "/" + key]],
             protocol="Author GPS inference; explicit polygon-based country adapter; no GPS metric without ground truth")
    original = json.loads((ROOT / "configs/geopaper_native_20261124.json").read_text())
    modelmeta = {x["key"]: x for x in source_inventory["models"]}
    native_specs = {}
    gaea = original["models"]["gaea"]
    gaea["attention"] = "sdpa"
    gaea["recipe"] = "author_location_inference_prompt_and_generation_sdpa_compatibility"
    gaea["known_limits"].append("SDPA replaces author FlashAttention2 explicitly; no claim of bitwise backend parity")
    gaea["official_source"] = json.loads((ROOT / "analysis/paper_sources_20261207/gaea/source_record.json").read_text())
    native_specs["gaea"] = gaea
    globe = original["models"]["globe"]
    readme = (ROOT / "analysis/paper_sources_20261207/globe/README.md").read_text(encoding="utf-8")
    prompt = ast.literal_eval(re.search(r'^prompt_cot\s*=\s*(".*")$', readme, re.M).group(1))
    globe.update(prompt=prompt, generation={"temperature": 0.6, "max_tokens": 512},
                 vllm_python=vllm, recipe="current_author_README_prompt_COT_vllm085_temperature06")
    globe["known_limits"] = ["Country-label adapter replaces kilometre scoring; current README recipe differs from historical eval recipe",
                              "vLLM 0.8.5 as currently recommended; single sequence, one MIG, fixed per-image seed"]
    globe["official_source"] = json.loads((ROOT / "analysis/paper_sources_20261207/globe/source_record.json").read_text())
    native_specs["globe"] = globe
    meta = modelmeta["hologeo"]
    author_relative = "analysis/paper_sources_20261207/hologeo/Eval_Code/evaluate_hologeo.py"
    native_specs["hologeo"] = {"key": "hologeo", "checkpoint": {
        "repo": meta["repo"], "revision": meta["revision"], "directory": "hologeo_" + meta["revision"][:12]},
        "recipe": "author_evaluate_hologeo_infer_geo_info_DEFAULT_GEO_PROMPT_3000_greedy_fp16_sdpa",
        "author_inference": source + "/" + author_relative,
        "author_inference_sha256": digest(ROOT / author_relative),
        "known_limits": ["Author inference is called directly; GPS geocoding/scoring is replaced by explicit country-field scoring",
                         "Fixed test UI masking is declared, as for every matched comparator"]}
    meta = modelmeta["geoagent"]
    author_path = ROOT / "analysis/paper_sources_20261207/geoagent/infer/infer.py"
    tree = ast.parse(author_path.read_text(encoding="utf-8"))
    klass = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "SingleImageInfer")
    system_method = next(n for n in klass.body if isinstance(n, ast.FunctionDef) and n.name == "_system_prompt")
    system_prompt = ast.literal_eval(system_method.body[0].value)
    native_specs["geoagent"] = {"key": "geoagent", "checkpoint": {
        "repo": meta["repo"], "revision": meta["revision"], "directory": "geoagent_" + meta["revision"][:12]},
        "recipe": "author_system_and_user_prompts_2048_greedy_transformers_backend_compatibility",
        "system": system_prompt,
        "prompt": "Based on the image, tell me the specific location and your thinking process",
        "attention": "sdpa", "generation": {"max_new_tokens": 2048, "do_sample": False},
        "author_source_sha256": digest(author_path),
        "known_limits": ["Native released weights and author prompts/generation; Transformers replaces Swift PtEngine explicitly",
                         "Country is only the first field in FinalAnswer; no invented GPS test ground truth",
                         "Shared masked test is a dataset adapter, not the paper's original evaluation dataset"]}
    for key, spec in native_specs.items():
        specs[key + "_native"] = spec
        specpath = source + "/campaign_specs/" + key + "_native.json"
        prefix = [modern, "-m", "geofusion.paper_native_country"]
        args = ["--spec", specpath, "--models-root", native_models]
        prep = [[base, setup, "modern"], prefix + ["download", *args]]
        if key == "globe":
            prep.append([base, setup, "vllm"])
        evaluate = []
        for suffix, flight in (("_validation", True), ("", False)):
            cmd = prefix + ["evaluate", *args, "--prepared", prepared, "--data-root", data,
                            "--output", output + "/" + key + "_native" + suffix]
            if flight:
                cmd.append("--preflight-only")
            evaluate.append(cmd)
        task(key + "_native", prep, evaluate, protocol=spec["recipe"])
    return {"name": name, "root": REMOTE_ROOT, "source": source, "output": output,
            "manifest_sha256": "ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68",
            "test_samples": 7504, "output_labels": 124, "supported_test_labels": 111,
            "allocation_budget_seconds": 248400, "maximum_concurrent_gpus": 1,
            "already_complete_do_not_rerun": ["qwen4", "qwen8", "llava_mistral", "georeasoner_native", "georeasoner_likelihood124"],
            "tasks": tasks}, specs


def main():
    policy_path = ROOT / "hpc/resource_policy.json"
    if policy_path.exists():
        policy = json.loads(policy_path.read_text(encoding="utf-8"))
        if not policy.get("automatic_dependency_chains", False):
            raise RuntimeError(
                "Bulk campaign submission is disabled by the user's resource policy: "
                "one individually requested job, credible runtime <=20 hours, "
                "no consecutive automatic jobs or self-requeue. See hpc/resource_policy.json."
            )
    receipt_path = ROOT / "artifacts/paper_campaign_20261207_deployment.json"
    if receipt_path.exists():
        raise RuntimeError("A campaign was already submitted; inspect its receipt instead of submitting twice")
    name = "paper_pipelines_" + datetime.now().strftime("%Y%m%d_%H%M%S")
    config, specs = build(name)
    stage = ROOT / "tmp" / name
    stage.mkdir(parents=True)
    (stage / "campaign.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    inventory = {}
    for folder in ("geobaseline", "geofusion"):
        for p in (ROOT / folder).glob("*.py"):
            inventory[p.relative_to(ROOT).as_posix()] = p
    for p in (ROOT / "artifacts/streetclip_visual_split_20261110").glob("*"):
        if p.is_file():
            inventory[p.relative_to(ROOT).as_posix()] = p
    for name2 in ("hpc/prepare_paper_campaign.py", "tests/test_paper_campaign.py", "tests/test_geobench.py",
                  "tests/test_geobench_audit.py", "tests/test_geobench_processor.py", "tests/test_geobench_peft.py", "tests/test_geopaper_native.py",
                  "analysis/paper_sources_20261207/hologeo/Eval_Code/evaluate_hologeo.py",
                  "analysis/paper_sources_20261207/geoagent/infer/infer.py",
                  "configs/geopaper_native_20261124.json"):
        inventory[name2] = ROOT / name2
    inventory["campaign.json"] = stage / "campaign.json"
    geometry = ROOT / "analysis/geoguessr_report_20261120/primary_sources/naturalearth_map_units.geojson"
    inventory["campaign_specs/countries.geojson"] = geometry
    for key, value in specs.items():
        p = stage / (key + ".json")
        p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
        inventory["campaign_specs/" + key + ".json"] = p
    hashes = {key: digest(path) for key, path in inventory.items()}
    archive = stage / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        for key, path in inventory.items():
            tar.add(path, arcname=key, recursive=False)
    uploaded = upload(archive, f"{REMOTE_ROOT}/tmp/{name}.tar.gz")
    result = remote_python(f'''
from pathlib import Path
import hashlib,json,subprocess,tarfile
root=Path({REMOTE_ROOT!r}).resolve();source=Path({config['source']!r});output=Path({config['output']!r})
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
base=str(root/'envs/foundation_v3/bin/python')
tests=['tests/test_paper_campaign.py','tests/test_geobench.py','tests/test_geobench_audit.py','tests/test_geobench_processor.py','tests/test_geobench_peft.py','tests/test_geopaper_native.py']
check=subprocess.run([base,'-m','pytest','-q','-p','no:cacheprovider',*tests],cwd=source,capture_output=True,text=True)
(output/'cpu_preflight.txt').write_text(check.stdout+check.stderr)
if check.returncode:raise RuntimeError(check.stdout+check.stderr)
test_output=check.stdout
verify="from pathlib import Path;from geofusion.geobench_train import verify_split;print(verify_split(Path('artifacts/streetclip_visual_split_20261110'))[-1]['manifest_sha256'])"
subprocess.run([base,'-c',verify],cwd=source,check=True,capture_output=True)
queue=subprocess.check_output(['squeue','-u','binhvp','-h','-o','%i|%j|%T'],text=True)
rows=[line.split('|') for line in queue.splitlines()]
ours=[r for r in rows if r[1] in ('phuc_lt_random','phuc_lt_full_train')]
dependency=next((r[0] for r in ours if r[1]=='phuc_lt_random'),next((r[0] for r in ours if r[1]=='phuc_lt_full_train'),None))
jobs=[]
for phase in ('prepare','evaluate'):
 batch=source/(phase+'.sbatch')
 gpu=('#SBATCH --gres=gpu:2g.35gb:1'+chr(10)) if phase=='evaluate' else ''
 batch.write_text(f"""#!/bin/bash
#SBATCH --account=uit
#SBATCH --partition=normal
#SBATCH --qos=mig2-35
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=2-23:00:00
{{gpu}}#SBATCH --requeue
set -euo pipefail
source {{root}}/projects/geoguessr/hpc/environment.sh
cd {{source}}
export OMP_NUM_THREADS=2 PYTHONUNBUFFERED=1 GEO_VLM_BUDGET_SECONDS=999999999
{{base}} -m geofusion.paper_campaign {{phase}} --config {{source}}/campaign.json
""")
 subprocess.run(['bash','-n',str(batch)],check=True)
 cmd=['sbatch','--parsable','--nice=1000','--job-name=phuc_papers_'+phase,f'--output={{root}}/logs/{name}_{{phase}}_%j.out',f'--error={{root}}/logs/{name}_{{phase}}_%j.err']
 if dependency:cmd.append('--dependency=afterany:'+dependency)
 cmd.append(str(batch))
 check=subprocess.run(cmd[:1]+['--test-only']+cmd[1:],capture_output=True,text=True)
 if check.returncode:raise RuntimeError(check.stderr)
 job=subprocess.check_output(cmd,text=True).strip().split(';')[0];assert job.isdigit()
 jobs.append({{'phase':phase,'job_id':job,'depends_afterany':dependency,'script':str(batch)}})
 dependency=job
result={{'name':{name!r},'source':str(source),'output':str(output),'jobs':jobs,'pipelines':{[t['key'] for t in config['tasks']]!r},'max_concurrent_gpus':1,'prior_jobs_unchanged':ours,'cpu_preflight':test_output,'submitted_at_utc':__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat()}}
(output/'submission.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result))
''', timeout=180)
    receipt_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "outputs/paper_pipeline_survey_20261207/campaign.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
