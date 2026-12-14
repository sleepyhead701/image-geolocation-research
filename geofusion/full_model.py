"""Load a matched pair of frozen full-training and uniform-dense checkpoints."""

from dataclasses import dataclass
from pathlib import Path
import math
import torch
from geobaseline.io import file_sha256, load_json
from .ema import apply_deltas
from .foundation_backbones import download_model, load_encoder
from .foundation_train import CountryHead
from .streetclip_views import encode_e2_tiles
from .top10 import rank_features
from .streetclip_views import NATIVE_SIZE
from .train import MANIFEST
from .uniform_dense import SIZE, encode_batch

REPO = Path(__file__).resolve().parents[1]
CONFIG = load_json(REPO / "configs/full_train.json")
SPLIT = REPO / "metadata/split"
SEEDS = tuple(CONFIG["seeds"])


def check_protocol(config):
    if (
        tuple(config["global_size"]) != SIZE
        or config["crop_size"] != NATIVE_SIZE
        or config["candidate_count"] != 10
        or config["returned_predictions"] != 5
        or config["reranker"]["method"] != "classwise"
        or config["cosine_scale"] != 25.0
    ):
        raise ValueError("Expected the fixed Top-10 full-data evaluation protocol")


check_protocol(CONFIG)


def native_model(root):
    directory = download_model("streetclip", root / "models")
    if directory is None or load_json(directory / "verified_weights.json") != CONFIG["pretrained"]:
        raise ValueError("Expected the pinned StreetCLIP revision and matching file hashes")
    return directory


def restore_head(state, device):
    head = CountryHead(768, 124, scale=CONFIG["cosine_scale"])
    head.load_state_dict(state)
    if not all(torch.isfinite(p).all() for p in head.parameters()):
        raise ValueError("Non-finite classifier weights")
    return head.eval().requires_grad_(False).to(device)


@dataclass
class Checkpoints:
    seed: int
    labels: list
    heads: tuple
    deltas: dict
    local_weight: float
    dense_weight: float

    def encoder(self, native, device):
        model, processor = load_encoder("streetclip", native, device)
        apply_deltas(model, self.deltas)
        return model, processor


def read_pair(base_path, dense_path, device, *, seed=None, reference=False):
    """The historical dense checkpoint embeds its old base path. Trust only the digest."""
    base = torch.load(base_path, map_location="cpu", weights_only=True)
    dense = torch.load(dense_path, map_location="cpu", weights_only=True)
    if "deltas" not in base or dense.get("mode") != "uniform_dense":
        raise ValueError(
            "Expected a merged full-training checkpoint and a uniform dense head, not v1"
        )
    s = base["seed"]
    if s not in SEEDS or s != dense["seed"] or (seed is not None and s != seed):
        raise ValueError("Checkpoint seed mismatch")
    sha = file_sha256(base_path)
    if dense["base_sha256"] != sha:
        raise ValueError("Dense head belongs to a different base checkpoint")
    labels = load_json(SPLIT / "labels.json")
    if base["labels"] != labels or dense["labels"] != labels or base["manifest_sha256"] != MANIFEST:
        raise ValueError("Unexpected label order or split")
    if (
        base["size"] != CONFIG["global_size"]
        or dense["size"] != base["size"]
        or base["crop_size"] != CONFIG["crop_size"]
        or base["scale"] != CONFIG["cosine_scale"]
        or base["native_weights"] != CONFIG["pretrained"]
    ):
        raise ValueError("Checkpoint backbone or image settings differ")
    if not all(math.isfinite(x) and x >= 0 for x in [base["lambda"], dense["weight"]]):
        raise ValueError("Invalid checkpoint coefficients")
    if reference:
        ref = load_json(REPO / "results/full_train_checkpoints.json")["seeds"][str(s)]
        if (
            sha != ref["base_sha256"]
            or file_sha256(dense_path) != ref["uniform_sha256"]
            or base["lambda"] != ref["lambda"]
            or dense["weight"] != ref["beta"]
        ):
            raise ValueError("Files do not match the published reference hashes")
    heads = tuple(
        restore_head(a, device) for a in (base["head"], base["local_head"], dense["auxiliary_head"])
    )
    return Checkpoints(s, labels, heads, base["deltas"], base["lambda"], dense["weight"])


@torch.inference_mode()
def predict_batch(pair, model, processor, images, device):
    # A single full-frame pass provides the global and dense features.
    features = encode_batch(images, model, processor, device)
    crops = encode_e2_tiles(images, model, processor, device)
    gx = torch.from_numpy(features["global"]).to(device)
    dx = torch.from_numpy(features["dense"]).to(device)
    return rank_features(pair.heads, gx, crops, dx, pair.local_weight, pair.dense_weight)
