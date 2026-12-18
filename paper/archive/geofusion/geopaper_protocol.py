"""Frozen country-evaluation protocol for author-released geolocation models.

The original single-answer track and the added 124-country likelihood ranking
are separate experiments. A single answer never masquerades as a Top-5 list.
This module has no torch/transformers dependency.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

from geobaseline.io import load_prepared
from .geobench_metrics import ranked_metrics

MANIFEST = "ec450201953174f9139410aae6b0f78cc332329b88dfdd51632f738b6d30ff68"
COUNTS = {"train": 34997, "val": 7495, "test": 7504}
RANK_QUESTION = (
    "Identify the country or territory where this image was taken. "
    "Answer with only its country or territory name, without a city or explanation."
)
METRICS = (
    "top1_accuracy", "top5_accuracy", "macro_f1_supported",
    "macro_f1_1-19", "macro_f1_20-99",
)
# Fixed before reading any new test output. No fuzzy match, geocoding,
# nearest-country fallback, or political/territorial merging is allowed.
ALIASES = {
    "usa": "United States", "u.s.a.": "United States", "us": "United States",
    "united states of america": "United States", "uk": "United Kingdom",
    "u.k.": "United Kingdom", "great britain": "United Kingdom",
    "czech republic": "Czechia", "türkiye": "Turkey", "turkiye": "Turkey",
    "åland": "Aland", "åland islands": "Aland", "aland islands": "Aland",
    "curaçao": "Curacao", "réunion": "Reunion", "reunion island": "Reunion",
    "republic of korea": "South Korea", "korea, republic of": "South Korea",
    "russian federation": "Russia", "lao pdr": "Laos",
    "lao people's democratic republic": "Laos", "swaziland": "Eswatini",
    "republic of north macedonia": "North Macedonia",
    "united republic of tanzania": "Tanzania",
    "u.s. virgin islands": "US Virgin Islands",
    "united states virgin islands": "US Virgin Islands",
}


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def benchmark(prepared):
    labels, rows, support, summary = load_prepared(prepared)
    if (summary["manifest_sha256"] != MANIFEST or summary["split_counts"] != COUNTS
            or len(labels) != 124 or len(rows) != 49996):
        raise ValueError("Require the immutable 49,996-image visual-grouped split")
    test = [r for r in rows if r["split"] == "test"]
    if len(test) != 7504:
        raise ValueError("Require all 7,504 test images")
    return labels, rows, test, support, summary


def normalize_country(name, labels, *, aliases=True):
    if not isinstance(name, str):
        return -1
    name = name.strip().strip('"\'').strip()
    lookup = {x.casefold(): i for i, x in enumerate(labels)}
    # Match declared dotted aliases before removing sentence punctuation.
    for candidate in (name, name.rstrip(".").strip()):
        result = lookup.get(candidate.casefold())
        if result is not None:
            return result
        if aliases:
            result = lookup.get(ALIASES.get(candidate.casefold(), "").casefold())
            if result is not None:
                return result
    return -1


def _json_country(text):
    # Parse only the explicit answer object, never country names in reasoning.
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            obj, _ = decoder.raw_decode(text[match.start():])
        except ValueError:
            end = text.find("}", match.start())
            if end < 0:
                continue
            try:
                obj = ast.literal_eval(text[match.start():end + 1])
            except (SyntaxError, ValueError, TypeError):
                continue
        if isinstance(obj, dict) and isinstance(obj.get("country"), str):
            return obj["country"]
    return None


def native_country(text, model, labels, *, aliases=True, country_parser="strict_object"):
    """Extract an explicit country without inventing alternatives or labels."""
    text = text.strip()
    if model == "globe":
        answer = re.search(r"<answer>(.*?)</answer>", text, re.S)
        body = answer.group(1) if answer else text
        found = re.search(r"(?im)^\s*country\s*:\s*([^\n]+)", body)
        name = found.group(1).strip() if found else None
    elif model == "georeasoner":
        if country_parser == "field_prefix_v1":
            from .georeasoner_output import explicit_country
            name, _ = explicit_country(text)
        elif country_parser == "strict_object":
            name = _json_country(text)
        else:
            raise ValueError("Unknown country parser")
    elif model == "gaea":
        name = _json_country(text)
        if name is None:
            explicit = re.search(r"(?im)^\s*country\s*:\s*([^\n]+)", text)
            name = explicit.group(1).strip() if explicit else None
        if name is None:
            # Official city-and-country answer: use only the final comma field.
            # 'Washington, D.C., United States' is valid; a list is not repaired.
            name = text.rsplit(",", 1)[-1].strip() if "," in text else text
    else:
        raise ValueError("Unknown model")
    idx = normalize_country(name, labels, aliases=aliases)
    return idx, {"country_text": name, "invalid_top1": idx < 0,
                 "normalization": "fixed_aliases" if aliases else "exact"}


def rank_from_scores(scores, labels):
    if len(scores) != len(labels) or not all(math.isfinite(float(v)) for v in scores):
        raise ValueError("Every one of the 124 candidate scores must be finite")
    return sorted(range(len(labels)), key=lambda i: (-float(scores[i]), i))[:5]


def score_predictions(records, predictions, labels, support, *, track, aliases=True,
                      country_parser="strict_object"):
    if len(predictions) != len(records):
        raise ValueError("No sample may be skipped from the evaluation denominator")
    if track not in {"native", "likelihood124"}:
        raise ValueError("Unknown track")
    ranks = []
    for i, (row, pred) in enumerate(zip(records, predictions)):
        if (pred["index"] != i or pred["relative_path"] != row["relative_path"]
                or pred["image_sha256"] != row["sha256"]):
            raise ValueError("Prediction identity/order differs from the fixed manifest")
        if track == "native":
            top, _ = native_country(pred["output"], pred["model"], labels, aliases=aliases,
                                    country_parser=country_parser)
            ranks.append([top, -1, -1, -1, -1])
        else:
            ranks.append(rank_from_scores(pred["country_logprobs"], labels))
    result, per_class = ranked_metrics([int(r["label_id"]) for r in records], ranks, labels, support)
    result.update(track=track, manifest_sha256=MANIFEST,
                  normalization="fixed_aliases" if aliases else "exact")
    if track == "native":
        result["country_parser"] = country_parser
    if track == "native":
        result["top5_accuracy"] = None
        result["top5_status"] = "not_provided_by_original_pipeline"
    return result, per_class


def flat_metrics(metrics):
    return {**{k: metrics[k] for k in METRICS[:3]},
            **{"macro_f1_" + g: metrics["cohorts_by_unique_image_count"][g]["macro_f1_supported"]
               for g in ("1-19", "20-99")}}


def read_journal(path, records, plan_hash):
    """Recover only an uncommitted final line; reject committed corruption."""
    path = Path(path)
    found = {}
    if not path.exists():
        return found
    offset = 0
    with path.open("rb") as f:
        for line in f:
            if not line.endswith(b"\n"):
                with path.open("r+b") as fix:
                    fix.truncate(offset)
                break
            try:
                item = json.loads(line)
                i = item["index"]
                if (not isinstance(i, int) or i < 0 or i >= len(records) or i in found
                        or item["plan_hash"] != plan_hash
                        or item["relative_path"] != records[i]["relative_path"]
                        or item["image_sha256"] != records[i]["sha256"]):
                    raise ValueError("Mismatched or repeated prediction")
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError("Corrupt committed prediction journal") from exc
            found[i] = item
            offset += len(line)
    return found


def bind_plan(directory, plan):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    dest = directory / "plan.json"
    if dest.exists() and json.loads(dest.read_text(encoding="utf8")) != plan:
        raise ValueError("Output already belongs to a different experiment; use a new folder")
    if not dest.exists():
        dest.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    return fingerprint(plan)


def sample_seed(seed, row):
    # Independent of skip/resume order, and independent of the true label.
    return (int(seed) + int(row["sha256"][:8], 16)) % (2 ** 31)
