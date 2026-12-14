"""Train one full-data StreetCLIP seed and its uniform dense head. No test scoring."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from filelock import FileLock
from geobaseline.io import load_json, file_sha256
from geobaseline.runtime import seed_everything
from .cache import canonical_hash
from .ema import apply_deltas, atomic_checkpoint, lora_deltas
from .ema_train import cpu_state, fit_classifier, fit_member
from .foundation_backbones import load_encoder
from .foundation_cache import RawImages
from .foundation_train import CountryHead
from .full_model import CONFIG, SEEDS, SPLIT, native_model, restore_head, read_pair
from .residual_cache import atomic_json
from .streetclip_adapt import attach_lora, encode_train
from .streetclip_lora_rerank import build_cache, split_cache, fit_reranker
from .streetclip_rerank import local_scores
from .top10 import lock_top5
from .train import MANIFEST, verify_split, verify_frozen_cache
from .uniform_dense import build_cache as cache_dense


def load_best(directory):
    return torch.load(directory / "best.pt", map_location="cpu", weights_only=True)


def adapt(out, seed, rows, labels, support, images, native, cache, device, proof):
    # The historical full-data branch had one member, with cap=max train count.
    # It retained every training row in manifest order. There is no model soup.
    frozen = np.load(cache / "features.npy", mmap_mode="r")
    subsets = {}
    tensors = {}
    for split in ("train", "val"):
        indices = [i for i, r in enumerate(rows) if r["split"] == split]
        subsets[split] = [rows[i] for i in indices]
        tensors[split] = (
            torch.from_numpy(frozen[indices].copy()).to(device),
            torch.tensor([int(rows[i]["label_id"]) for i in indices], device=device),
        )
    seed_everything(seed, True)
    anchor = cpu_state(CountryHead(frozen.shape[1], len(labels)))
    member_seed = seed + CONFIG["member_seed_offset"]
    warm = fit_classifier(
        out / "warmup",
        member_seed,
        tensors["train"],
        tensors["val"],
        labels,
        support,
        CONFIG["warmup"],
        proof,
        anchor,
    )
    head = CountryHead(frozen.shape[1], len(labels)).to(device)
    head.load_state_dict(load_best(out / "warmup")["head"])
    seed_everything(member_seed, True)
    model, processor = load_encoder("streetclip", native, device)
    attach_lora(model, CONFIG["lora"])
    train = subsets["train"]
    sample = RawImages(images, train[:8])
    with torch.no_grad():
        x = encode_train(
            [sample[i][0] for i in range(len(sample))],
            model,
            processor,
            device,
            tuple(CONFIG["global_size"]),
        )
        if (x * tensors["train"][0][: len(sample)]).sum(1).min().item() < 0.995:
            raise ValueError("Initial LoRA features differ from the pinned frozen cache")
    del tensors
    trained = fit_member(
        out / "finetune",
        member_seed,
        model,
        head,
        processor,
        images,
        train,
        subsets["val"],
        labels,
        support,
        CONFIG["finetune"],
        dict(proof, warmup_sha256=warm["checkpoint_sha256"]),
    )
    checkpoint = load_best(out / "finetune")
    return lora_deltas(checkpoint["adapters"], CONFIG["lora"]), checkpoint["head"], trained


def fit_base(out, seed, rows, labels, support, device, proof, initial):
    cache = out / "features"
    gx, crops, y, _ = split_cache(cache, rows, device, "train")
    vx, vcrops, vy, _ = split_cache(cache, rows, device, "val")
    classifier = fit_classifier(
        out / "classifier",
        seed,
        (gx, y),
        (vx, vy),
        labels,
        support,
        CONFIG["classifier"],
        proof,
        initial,
    )
    head = restore_head(load_best(out / "classifier")["head"], device)
    with torch.no_grad():
        base = head(gx)
        validation = head(vx)
    local = fit_reranker(
        out / "local",
        seed,
        (crops, y, base),
        (vcrops, vy, validation),
        labels,
        support,
        device,
        dict(proof, classifier_sha256=classifier["checkpoint_sha256"]),
        config=CONFIG["reranker"],
    )
    return head, restore_head(load_best(out / "local")["model"], device), classifier, local


def fit_dense(
    out, seed, rows, labels, support, images, device, model, processor, head, local, weight, proof
):
    data = {}
    for split in ("train", "val"):
        gx, crops, y, records = split_cache(out / "features", rows, device, split)
        target = out / "dense_features" / split
        spec = dict(
            proof,
            seed=seed,
            mode="uniform_dense",
            split=split,
            paths_sha256=canonical_hash([r["relative_path"] for r in records]),
        )
        cache_dense(
            target,
            records,
            images,
            model,
            processor,
            head,
            device,
            spec,
            gx.cpu().numpy(),
            batch_size=4,
            workers=CONFIG["finetune"]["workers"],
        )
        vectors = torch.from_numpy(np.load(target / "dense.npy", allow_pickle=False)).to(device)
        with torch.no_grad():
            g = head(gx)
            base = g + weight * local_scores(local, crops, "classwise")
            # The auxiliary coefficient was calibrated before the subsequent K study.
            if split == "val":
                base = lock_top5(base, g)
        data[split] = (vectors, y, base)
    return fit_reranker(
        out / "auxiliary",
        seed,
        data["train"],
        data["val"],
        labels,
        support,
        device,
        proof,
        config=CONFIG["reranker"],
    )


def train_seed(root, prepared, seed, device):
    labels, rows, support, _ = verify_split(prepared)
    out = root / "runs/full_train" / f"seed_{seed}"
    out.mkdir(parents=True, exist_ok=True)
    images = root / "data/compressed_dataset"
    cache = root / "cache/streetclip672"
    native = native_model(root)
    frozen = verify_frozen_cache(cache, rows, CONFIG["pretrained"])
    plan = {
        "seed": seed,
        "manifest_sha256": MANIFEST,
        "config": CONFIG,
        "frozen_sha256": frozen["sha256"],
    }
    if (out / "plan.json").exists() and load_json(out / "plan.json") != plan:
        raise ValueError("Run configuration changed. Use a separate run directory.")
    atomic_json(out / "plan.json", plan)
    base_path = out / "base.pt"
    dense_path = out / "uniform.pt"
    done = out / "training_complete.json"
    if done.exists():
        report = load_json(done)
        if any(file_sha256(out / k) != v for k, v in report["sha256"].items()):
            raise ValueError("Trained checkpoint pair changed")
        read_pair(base_path, dense_path, "cpu", seed=seed)
        return report
    proof = {"plan_sha256": canonical_hash(plan)}
    delta, initial, member = adapt(
        out, seed, rows, labels, support, images, native, cache, device, proof
    )
    model, processor = load_encoder("streetclip", native, device)
    apply_deltas(model, delta)
    proof["finetune_sha256"] = member["checkpoint_sha256"]
    # Only train and validation embeddings are needed here. Test is a separate command.
    fit_rows = [r for r in rows if r["split"] in ("train", "val")]
    features = build_cache(
        out / "features",
        fit_rows,
        images,
        model,
        processor,
        device,
        dict(proof, seed=seed, manifest_sha256=MANIFEST),
        workers=CONFIG["finetune"]["workers"],
    )
    proof["features_sha256"] = features["sha256"]
    head, local, crt, selection = fit_base(
        out, seed, fit_rows, labels, support, device, proof, initial
    )
    aux = fit_dense(
        out,
        seed,
        fit_rows,
        labels,
        support,
        images,
        device,
        model,
        processor,
        head,
        local,
        selection["weight"],
        dict(
            proof,
            classifier_sha256=crt["checkpoint_sha256"],
            local_sha256=selection["checkpoint_sha256"],
        ),
    )
    receipt = {
        "seed": seed,
        "finetune": member,
        "classifier": crt,
        "local": selection,
        "uniform": aux,
        "candidate_policy": "B1_top10",
        "test_used_for_selection": False,
    }
    atomic_json(out / "validation.json", receipt)
    atomic_checkpoint(
        base_path,
        {
            "version": "full-train-v2",
            "seed": seed,
            "deltas": delta,
            "head": cpu_state(head),
            "local_head": cpu_state(local),
            "lambda": selection["weight"],
            "labels": labels,
            "size": CONFIG["global_size"],
            "crop_size": CONFIG["crop_size"],
            "scale": CONFIG["cosine_scale"],
            "native_weights": CONFIG["pretrained"],
            "manifest_sha256": MANIFEST,
        },
    )
    atomic_checkpoint(
        dense_path,
        {
            "version": "uniform-v2",
            "mode": "uniform_dense",
            "seed": seed,
            "base_sha256": file_sha256(base_path),
            "auxiliary_head": load_best(out / "auxiliary")["model"],
            "weight": aux["weight"],
            "labels": labels,
            "size": CONFIG["global_size"],
        },
    )
    read_pair(base_path, dense_path, "cpu", seed=seed)
    report = {
        "seed": seed,
        "sha256": {k: file_sha256(out / k) for k in ("base.pt", "uniform.pt", "validation.json")},
        "lambda": selection["weight"],
        "beta": aux["weight"],
        "test_evaluated": False,
    }
    atomic_json(done, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--prepared", type=Path, default=SPLIT)
    parser.add_argument("--seed", type=int, required=True, choices=SEEDS)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Training requires a CUDA GPU")
    root = args.root.resolve()
    output = root / "runs/full_train"
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with FileLock(str(output / f"seed_{args.seed}.lock"), timeout=0):
        print(json.dumps(train_seed(root, args.prepared, args.seed, torch.device("cuda"))))


if __name__ == "__main__":
    main()
