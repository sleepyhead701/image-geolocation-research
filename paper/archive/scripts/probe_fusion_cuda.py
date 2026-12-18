"""One full-resolution CUDA/AMP update; random inputs, no accuracy claims."""
from pathlib import Path
import argparse
import json
import time

import torch

from geofusion.model import GeoFusion
from geofusion.road import ROAD_DIM


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", default="artifacts/fusion_cuda_verification.json")
    args = parser.parse_args()
    b = args.batch_size
    if b < 2:
        parser.error("Use batch size >= 2 to test present and missing crops")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.set_num_threads(2)
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(406)
    model = GeoFusion(124, pretrained=False).cuda()
    model.set_phase(False)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda", init_scale=1024.)
    mask = torch.ones(b, 4, dtype=torch.bool, device="cuda")
    mask[-1] = False
    batch = (torch.rand(b, 3, 256, 512, device="cuda"), torch.rand(b, 4, 3, 160, 160, device="cuda"),
             mask, torch.rand(b, ROAD_DIM, device="cuda"), torch.rand(b, 4, device="cuda"))
    batch[3][:, -2] = 1
    began = time.monotonic()
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(*batch)
        loss = torch.nn.functional.cross_entropy(logits.float(), torch.arange(b, device="cuda") % 124)
    assert torch.isfinite(loss)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(optimizer)
    scaler.update()
    torch.cuda.synchronize()
    result = {"purpose": "Full-resolution random-input CUDA AMP smoke update, not a benchmark",
              "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
              "batch_size": b, "scene_shape": [3, 256, 512], "crop_shape": [4, 3, 160, 160],
              "output_shape": list(logits.shape), "finite_loss": True,
              "peak_allocated_mib": torch.cuda.max_memory_allocated()/1024**2,
              "seconds": time.monotonic()-began}
    path = Path(args.output)
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps(result))


if __name__ == "__main__":
    main()
