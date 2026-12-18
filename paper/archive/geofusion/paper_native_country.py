"""Author geolocation inference with a separately labelled country-metric adapter."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from .paper_campaign import digest, save


def answer_country(text):
    """HoloGeo's final country field, never an incidental reasoning mention."""
    blocks = re.findall(r"<answer>\s*(.*?)\s*</answer>", text, flags=re.I | re.S)
    if not blocks:
        last = re.search(r"<answer>\s*(.*)$", text, flags=re.I | re.S)
        blocks = [last.group(1)] if last else []
    if not blocks:
        return None
    body = blocks[-1]
    match = re.search(r'["“]?\bcountry\b["”]?\s*[:=]\s*["“]([^"”\r\n]+)["”]', body, re.I)
    return match.group(1).strip() if match else None


def geoagent_country(text):
    """Read only the explicit FinalAnswer field, whose first item is country."""
    match = re.search(r'"FinalAnswer"\s*:\s*"((?:\\.|[^"\\])*)"', text)
    if not match:
        return None
    try:
        answer = json.loads('"' + match.group(1) + '"')
    except ValueError:
        return None
    return answer.split(";", 1)[0].strip() or None


def load_author(path, expected):
    if digest(path) != expected:
        raise ValueError("Author inference source changed")
    spec = importlib.util.spec_from_file_location("pinned_hologeo_evaluator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def start_globe(spec, models_root, output):
    import requests
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    name = "globe-native-" + spec["checkpoint"]["revision"][:12]
    command = [spec["vllm_python"], "-m", "vllm.entrypoints.openai.api_server",
               "--model", str(models_root / spec["checkpoint"]["directory"]),
               "--served-model-name", name, "--host", "127.0.0.1", "--port", str(port),
               "--gpu-memory-utilization", "0.90", "--max-model-len", "8096",
               "--max-num-seqs", "1", "--dtype", "bfloat16", "--seed", "406"]
    log = (output / "vllm_server.log").open("ab", buffering=0)
    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}/v1"
    try:
        for _ in range(360):
            if process.poll() is not None:
                raise RuntimeError("GLOBE's local vLLM server exited; see vllm_server.log")
            try:
                response = requests.get(base + "/models", timeout=2)
                if response.ok:
                    save(output / "server_command.json", {"command": command})
                    return process, log, base
            except requests.RequestException:
                pass
            time.sleep(2)
        raise TimeoutError("GLOBE server did not become ready")
    except BaseException:
        process.terminate()
        process.wait(timeout=30)
        log.close()
        raise


def download(spec, models_root):
    from .geobench_vlm import prefetch
    for name in ("base", "checkpoint"):
        if name in spec:
            item = spec[name]
            prefetch({"repo": item["repo"], "revision": item["revision"]}, models_root / item["directory"])


def evaluate(spec, models_root, prepared, data_root, output, validation_only=False):
    import torch
    from geobaseline.io import save_csv
    from geobaseline.preprocessing import mask_interface
    from .foundation_cache import RawImages
    from .geobench_metrics import ranked_metrics
    from .geopaper_protocol import benchmark, bind_plan, normalize_country, native_country, read_journal, sample_seed
    from .geopaper_runtime import ModernHF, GlobeAPI

    if not torch.cuda.is_available() or not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Native inference requires a Slurm GPU allocation")
    labels, rows, test, support, summary = benchmark(prepared)
    records = [r for r in rows if r["split"] == "val"][:2] if validation_only else test
    plan = {"model": spec, "manifest_sha256": summary["manifest_sha256"],
            "samples": len(records), "preflight_only": validation_only, "ui_mask": True,
            "inference_recipe": spec["recipe"], "metric_adapter": "country labels, not GPS distance",
            "top5_provided": False, "source_sha256": digest(__file__)}
    output.mkdir(parents=True, exist_ok=True)
    plan_hash = bind_plan(output, plan)
    if (output / "complete.json").exists():
        return
    download(spec, models_root)
    torch.set_num_threads(2)
    server = None
    author = None
    scratch = output / "input_frame.png"
    try:
        if spec["key"] == "hologeo":
            author = load_author(spec["author_inference"], spec["author_inference_sha256"])
            runner = None
            proof = {"author_source_sha256": spec["author_inference_sha256"],
                     "author_function": "infer_geo_info", "prompt": author.DEFAULT_GEO_PROMPT,
                     "generation": {"max_new_tokens": 3000, "temperature": 0.0},
                     "attention": "sdpa", "dtype": "float16"}
        elif spec["key"] == "globe":
            server, server_log, url = start_globe(spec, models_root, output)
            runner = GlobeAPI(spec, url)
            proof = runner.proof
        else:
            runner = ModernHF(spec, models_root)
            proof = runner.proof
        save(output / "loading_proof.json", proof)
        journal = output / "predictions.jsonl"
        found = read_journal(journal, records, plan_hash)
        images = RawImages(data_root, records)
        with journal.open("ab", buffering=0) as stream:
            for i, row in enumerate(records):
                if i in found:
                    continue
                image = mask_interface(images[i][0])
                seed = sample_seed(406, row)
                if author:
                    image.save(scratch, format="PNG")
                    answer = author.infer_geo_info(str(scratch), author.DEFAULT_GEO_PROMPT,
                        model_dir=str(models_root / spec["checkpoint"]["directory"]),
                        device=0, temperature=0.0, max_new_tokens=3000,
                        attn_implementation="sdpa", local_files_only=True)
                    name = answer_country(answer)
                    top = normalize_country(name, labels)
                    diagnostic = {"country_text": name, "author_generation": True}
                else:
                    answer, diagnostic = runner.native(image, seed)
                    if spec["key"] == "geoagent":
                        name = geoagent_country(answer)
                        top = normalize_country(name, labels)
                        parsed = {"country_text": name, "invalid_top1": top < 0}
                    else:
                        top, parsed = native_country(answer, spec["key"], labels)
                    diagnostic.update(parsed)
                entry = {"index": i, "relative_path": row["relative_path"], "image_sha256": row["sha256"],
                         "plan_hash": plan_hash, "model": spec["key"], "output": answer,
                         "top_ids": [top, -1, -1, -1, -1], "detail": diagnostic}
                stream.write((json.dumps(entry, ensure_ascii=False) + "\n").encode())
                os.fsync(stream.fileno())
                found[i] = entry
                if len(found) % 25 == 0 or len(found) == len(records):
                    print(json.dumps({"model": spec["key"], "completed": len(found), "total": len(records)}), flush=True)
        if set(found) != set(range(len(records))):
            raise ValueError("Incomplete prediction journal")
        metrics, per_class = ranked_metrics([int(r["label_id"]) for r in records],
            [found[i]["top_ids"] for i in range(len(records))], labels, support)
        metrics.update(top5_accuracy=None, top5_status="not_provided_by_native_pipeline",
            manifest_sha256=summary["manifest_sha256"], model=spec,
            preflight_only=validation_only, predictions_sha256=digest(journal),
            track="author_inference_country_metric_adapter", complete=True)
        save_csv(output / "per_class.csv", per_class, list(per_class[0]))
        save(output / "metrics.json", metrics)
        save(output / "complete.json", {"plan": plan, "metrics": metrics})
    finally:
        scratch.unlink(missing_ok=True)
        if server is not None:
            server.terminate()
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()
            server_log.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("download", "evaluate"))
    for key in ("spec", "models-root", "prepared", "data-root", "output"):
        parser.add_argument("--" + key, type=Path, required=key in {"spec", "models-root"})
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    spec = json.loads(args.spec.read_text())
    if args.stage == "download":
        download(spec, args.models_root)
    else:
        evaluate(spec, args.models_root, args.prepared, args.data_root, args.output, args.preflight_only)


if __name__ == "__main__":
    main()
