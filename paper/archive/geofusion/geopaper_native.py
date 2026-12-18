"""Resumable native-answer and separately labelled likelihood-124 evaluation.

This CLI never submits a Slurm job. ``download`` and GPU stages require an
explicit invocation; preparation and reporting are CPU-only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

from geobaseline.io import file_sha256, load_json, save_csv
from .geopaper_protocol import (benchmark, bind_plan, fingerprint, flat_metrics,
                               read_journal, sample_seed, score_predictions, METRICS)


def spec_and_assets(config, key):
    config = load_json(config)
    return config, config["models"][key]


def verify_assets(config, spec, models_root):
    required = [spec["checkpoint"]]
    if spec.get("base"):
        required.append(spec["base"])
    proofs = {}
    for item in required:
        directory = models_root / item["directory"]
        marker = load_json(directory / "verified_assets.json")
        if marker["repo"] != item["repo"] or marker["revision"] != item["revision"]:
            raise ValueError("Checkpoint marker differs from the pinned release")
        for name, sha in marker["sha256"].items():
            if file_sha256(directory / name) != sha:
                raise ValueError("Checkpoint bytes changed: " + name)
        proofs[item["directory"]] = marker
    return proofs


def download(config, spec, models_root):
    from .geopaper_assets import download_file, extract_adapter
    required = [spec["checkpoint"]] + ([spec["base"]] if spec.get("base") else [])
    for item in required:
        root = models_root / item["directory"]
        root.mkdir(parents=True, exist_ok=True)
        hashes = {}
        for entry in item["files"]:
            hashes[entry["rfilename"]] = download_file(item["repo"], item["revision"], entry, root)
        for archive in item.get("archives", []):
            values = extract_adapter(root / archive, root / archive[:-4], archive[:-4])
            hashes.update({archive[:-4] + "/" + k: v for k, v in values.items()})
        marker = {"repo": item["repo"], "revision": item["revision"], "sha256": hashes}
        (root / "verified_assets.json").write_text(json.dumps(marker, indent=2), encoding="utf8")


def versions():
    from importlib.metadata import PackageNotFoundError, version
    result = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "qwen-vl-utils", "vllm", "Pillow"):
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def finish_preflight(output, found, guard, phash, track):
    if set(found) != {0, 1}:
        raise ValueError("Both validation samples must complete")
    if track == "likelihood124":
        for item in found.values():
            check = item.get("cached_vs_full_forward", {})
            if (len(check.get("errors", [])) != 3
                    or not all(math.isfinite(v) for v in check["errors"]) or max(check["errors"]) > .2):
                raise ValueError("Validation likelihood parity evidence is missing")
    (output / "preflight_complete.json").write_text(json.dumps({
        "validation_samples": 2, "test_samples": 0, "plan_hash": phash,
        "guard_fingerprint": guard, "classification_scores_not_reported": True}), encoding="utf8")


def run(args, config, spec):
    from PIL import Image, ImageOps
    from geobaseline.preprocessing import mask_interface
    from .geopaper_runtime import GeoReasonerHF, GlobeAPI, ModernHF
    labels, rows, records, support, summary = benchmark(args.prepared)
    asset_proofs = verify_assets(config, spec, args.models_root)
    runtime_versions = versions()
    wanted = config["environments"][spec["environment"]]
    if args.track == "likelihood124" and spec["key"] == "globe":
        wanted = config["environments"]["modern"]
    for package, value in wanted.get("required_versions", {}).items():
        if runtime_versions.get(package) != value:
            raise RuntimeError(f"Wrong isolated runtime: {package}={runtime_versions.get(package)}; require {value}")
    if args.preflight_only:
        records = [r for r in rows if r["split"] == "val"][:2]
    sources = ["geopaper_native.py", "geopaper_protocol.py", "geopaper_scoring.py", "geopaper_runtime.py",
               "georeasoner_output.py",
               "geobench_metrics.py", "geobench_peft.py"]
    plan = {"version": 1, "model": spec, "asset_fingerprint": fingerprint(asset_proofs),
            "track": args.track, "seed": args.seed if args.track == "native" else None,
            "manifest_sha256": summary["manifest_sha256"], "samples": len(records),
            "split": "val" if args.preflight_only else "test", "preflight_only": args.preflight_only,
            "ui_mask": True, "normalization": "fixed_aliases_with_exact_sensitivity",
            "country_parser": args.country_parser,
            "implementation": {n: file_sha256(Path(__file__).with_name(n)) for n in sources},
            "preprocessing_sha256": file_sha256(Path(__file__).parents[1] / "geobaseline/preprocessing.py"),
            "versions": runtime_versions,
            "original_pipeline": args.track == "native",
            "top5_extension": None if args.track == "native" else config["ranking_extension"]}
    phash = bind_plan(args.output, plan)
    guard = fingerprint({k: v for k, v in plan.items() if k not in {"samples", "split", "preflight_only"}})
    if not args.preflight_only:
        gate = args.output.parent / "validation" / args.track / "preflight_complete.json"
        if (not gate.exists() or load_json(gate).get("guard_fingerprint") != guard
                or load_json(gate).get("validation_samples") != 2):
            raise RuntimeError("Run and pass the matching two-image VALIDATION preflight before the full test: " + str(gate))
    journal = args.output / "predictions.jsonl"
    found = read_journal(journal, records, phash)
    if len(found) == len(records):
        if not args.preflight_only:
            finish(args.output, records, found, labels, support, args.track, country_parser=args.country_parser)
        else:
            finish_preflight(args.output, found, guard, phash, args.track)
        return
    spec = {**spec, "labels": labels}
    try:
        if spec["key"] == "globe" and args.track == "native":
            runtime = GlobeAPI(spec, args.api_base)
        elif spec["key"] == "georeasoner":
            runtime = GeoReasonerHF(spec, args.models_root)
        else:
            runtime = ModernHF(spec, args.models_root)
    except Exception as exc:
        (args.output / "initialization_failed.json").write_text(json.dumps({
            "model": spec["key"], "exception": type(exc).__name__, "reason": str(exc),
            "plan_hash": phash, "fallback_to_another_model": False}), encoding="utf8")
        raise
    (args.output / "loading_proof.json").write_text(json.dumps(runtime.proof, indent=2), encoding="utf8")
    temporary = args.output / "masked_inputs"
    temporary.mkdir(exist_ok=True)
    began = time.monotonic()
    with journal.open("ab", buffering=0) as stream:
        for index, row in enumerate(records):
            if index in found:
                continue
            raw = (args.data_root / row["relative_path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != row["sha256"]:
                raise ValueError("Image differs from the fixed test manifest")
            import io
            with Image.open(io.BytesIO(raw)) as original:
                image = mask_interface(ImageOps.exif_transpose(original).convert("RGB"))
            # A hashed temporary name prevents country-directory leakage into
            # the legacy Qwen image-path tokens. No lossy JPEG recompression.
            image_path = temporary / (row["sha256"] + ".png")
            if spec["key"] == "georeasoner":
                image.save(image_path)
                media = image_path
            else:
                media = image
            entry = {"index": index, "relative_path": row["relative_path"], "image_sha256": row["sha256"],
                     "plan_hash": phash, "model": spec["key"]}
            if args.track == "native":
                answer, details = runtime.native(media, sample_seed(args.seed, row))
                entry.update(output=answer, generation_details=details)
            else:
                scores, details = runtime.ranking(media)
                entry.update(country_logprobs=scores, scoring_details=details)
                if args.preflight_only:
                    chosen = [labels.index(n) for n in ("Aland", "United States", "South Georgia and South Sandwich Islands")]
                    reference = runtime.reference_scores(media, chosen)
                    errors = [abs(scores[i] - r) for i, r in zip(chosen, reference)]
                    # BF16 kernels need not be bitwise identical for full versus
                    # cached forwards. This fixed tolerance is set before test.
                    entry["cached_vs_full_forward"] = {"candidate_indices": chosen, "errors": errors,
                                                        "fixed_absolute_tolerance": .2}
                    if not all(math.isfinite(v) for v in errors) or max(errors) > .2:
                        raise ValueError("KV-cache ranking failed validation parity: " + str(errors))
            stream.write((json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n").encode())
            os.fsync(stream.fileno())
            found[index] = entry
            image.close()
            if image_path.exists():
                image_path.unlink()
            if len(found) % 25 == 0 or len(found) == len(records):
                print(json.dumps({"model": spec["key"], "track": args.track, "done": len(found),
                                  "total": len(records), "session_seconds": time.monotonic() - began}), flush=True)
    if not args.preflight_only:
        finish(args.output, records, found, labels, support, args.track, country_parser=args.country_parser)
    else:
        finish_preflight(args.output, found, guard, phash, args.track)


def finish(output, records, found, labels, support, track, *, country_parser="strict_object"):
    if set(found) != set(range(len(records))) or len(records) != 7504:
        raise ValueError("Only a complete 7,504-image test may receive final scores")
    predictions = [found[i] for i in range(len(records))]
    metrics, pc = score_predictions(records, predictions, labels, support, track=track,
                                   country_parser=country_parser)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
    save_csv(output / "per_class.csv", pc, list(pc[0]))
    if track == "native":
        sensitivity, _ = score_predictions(records, predictions, labels, support, track=track, aliases=False,
                                           country_parser=country_parser)
        (output / "exact_name_sensitivity.json").write_text(json.dumps(sensitivity, indent=2), encoding="utf8")
    (output / "complete.json").write_text(json.dumps({"samples": 7504, "metrics": flat_metrics(metrics),
        "predictions_sha256": file_sha256(output / "predictions.jsonl")}, indent=2), encoding="utf8")


def report(args):
    config = load_json(args.config)
    baseline = load_json(args.baseline)
    if (baseline["manifest_sha256"] != config["manifest_sha256"]
            or baseline["samples_per_run"] != 7504 or baseline["supported_test_labels"] != 111):
        raise ValueError("StreetCLIP comparator belongs to another test")
    ours = next(x for x in baseline["results"] if x["key"] == "ours")
    reference = {k: ours["stats"][k]["mean"] for k in METRICS}
    tables = {}
    for track in ("native", "likelihood124"):
        table = [{"model": "StreetCLIP LoRA672 cosineLA rerank (mean 3 seeds)", "status": "completed",
                  **{k + "_pct": 100 * v for k, v in reference.items()}}]
        for key in config["models"]:
            directory = args.runs / key / track
            if not (directory / "complete.json").exists():
                table.append({"model": key, "status": "not_run_or_incomplete",
                              **{k + "_pct": None for k in METRICS}})
                continue
            plan = load_json(directory / "plan.json")
            if (plan["manifest_sha256"] != config["manifest_sha256"] or plan["samples"] != 7504
                    or plan["preflight_only"] or plan["track"] != track
                    or plan["model"] != config["models"][key]):
                raise ValueError("Do not mix preflight or another test into the table")
            labels, _, records, support, _ = benchmark(args.prepared)
            journal = directory / "predictions.jsonl"
            complete = load_json(directory / "complete.json")
            if file_sha256(journal) != complete["predictions_sha256"]:
                raise ValueError("Saved predictions were modified")
            found = read_journal(journal, records, fingerprint(plan))
            recalculated, _ = score_predictions(records, [found[i] for i in range(7504)],
                                                 labels, support, track=track,
                                                 country_parser=plan.get("country_parser", "strict_object"))
            values = flat_metrics(recalculated)
            table.append({"model": key, "status": "completed", **{k + "_pct": None if v is None else 100*v
                         for k, v in values.items()}, **{"delta_" + k + "_pp": None if v is None else 100*(v-reference[k])
                         for k, v in values.items()}})
        tables[track] = table
    args.output.mkdir(parents=True, exist_ok=True)
    for track, table in tables.items():
        fields = list(dict.fromkeys(k for row in table for k in row))
        save_csv(args.output / (track + "_comparison.csv"), table, fields)
    (args.output / "comparison.json").write_text(json.dumps({"tables": tables,
        "native_top5": "N/A: original pipeline supplies one country",
        "likelihood124": "Our separate deterministic candidate-scoring extension; not the original paper pipeline",
        "baseline_sha256": file_sha256(args.baseline),
        "baseline_stats": ours["stats"], "original_dataset_scores_not_reproduced": True,
        "model_recipes": {key: {"recipe": spec["recipe"], "checkpoint": {
            "repo": spec["checkpoint"]["repo"], "revision": spec["checkpoint"]["revision"]},
            "limits": spec["known_limits"]} for key, spec in config["models"].items()}}, indent=2), encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("download", "evaluate", "report"))
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--model", choices=("georeasoner", "gaea", "globe"))
    p.add_argument("--models-root", type=Path)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--data-root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--track", choices=("native", "likelihood124"), default="native")
    p.add_argument("--api-base", default="http://127.0.0.1:8017/v1")
    p.add_argument("--seed", type=int, default=406)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--country-parser", choices=("strict_object", "field_prefix_v1"), default="strict_object")
    p.add_argument("--runs", type=Path)
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    if args.stage == "report":
        if not all((args.runs, args.baseline, args.prepared)):
            p.error("report requires --runs --baseline --prepared")
        report(args)
    else:
        if not args.model or not args.models_root:
            p.error("download/evaluate require --model --models-root")
        config, spec = spec_and_assets(args.config, args.model)
        if args.stage == "download":
            download(config, spec, args.models_root)
        else:
            if not args.prepared or not args.data_root:
                p.error("evaluate requires --prepared --data-root")
            run(args, config, spec)


if __name__ == "__main__":
    main()
