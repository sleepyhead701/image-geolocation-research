"""Integration probe: torchrun --nproc_per_node=2 tests/ddp_probe.py --output ..."""
import argparse
from pathlib import Path
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.utils.data import DataLoader, TensorDataset

from geobaseline.data import EvaluationShardSampler
from geobaseline.evaluation import evaluate
from geobaseline.io import save_json
from geobaseline.runtime import cleanup, setup


def probe(device, rank, world, output):
    try:
        logits = torch.tensor([[3., 0, 0], [0, 3., 0], [0, 0, 3.], [0, 3., 0], [3., 0, 0]])
        targets = torch.tensor([0, 1, 2, 0, 1])
        dataset = TensorDataset(logits, targets, torch.arange(5))
        # For five samples, rank 0 forwards twice and rank 1 only once.
        loader = DataLoader(dataset, batch_size=2, sampler=EvaluationShardSampler(dataset, rank, world))
        support = [{"train": 1, "unique_images": 3} for _ in range(3)]
        metrics, _, _, predictions = evaluate(torch.nn.Identity(), loader, device, ["A", "B", "C"], support,
                                               amp=False, collect_predictions=True)
        assert metrics["samples"] == 5 and metrics["top1_accuracy"] == 3 / 5
        assert [r["index"] for r in predictions] == list(range(5))
        if rank == 0:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            save_json(output, {"world_size": world, "samples": 5, "top1_accuracy": 0.6,
                                    "unique_prediction_indices": [r["index"] for r in predictions], "passed": True})
    finally:
        cleanup()


def spawn_worker(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2)
    probe(torch.device("cpu"), rank, 2, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--spawn-file-store", action="store_true", help="Test Windows builds without libuv/TCPStore")
    args = parser.parse_args()
    if args.spawn_file_store:
        with tempfile.TemporaryDirectory(prefix="geo_ddp_") as directory:
            rendezvous = (Path(directory) / "store").resolve().as_uri()
            mp.spawn(spawn_worker, args=(rendezvous, args.output), nprocs=2, join=True)
    else:
        device, rank, world = setup("cpu")
        probe(device, rank, world, args.output)


if __name__ == "__main__":
    main()
