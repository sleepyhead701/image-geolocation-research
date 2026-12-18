"""Validation-only timing admission for the existing country-text baseline."""
import argparse
import json
from pathlib import Path
import time


def project_runtime(seconds, samples, test_samples=7504, safety_factor=8):
    if seconds <= 0 or samples < 8 or safety_factor < 1:
        raise ValueError("Invalid throughput measurement")
    return seconds / samples * test_samples * safety_factor + 1800


def main():
    import torch
    from torch.utils.data import DataLoader
    from transformers import CLIPModel, CLIPProcessor
    from geobaseline.preprocessing import mask_interface
    from .foundation_backbones import MODELS, download_model
    from .foundation_cache import RawImages, collate_images
    from .geobench_train import verify_split
    from .paper_campaign import save

    p = argparse.ArgumentParser(description=__doc__)
    for name in ("models-root", "prepared", "data-root", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    a = p.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("The admission probe requires the same allocated GPU")
    torch.set_num_threads(2)
    labels, rows, support, summary = verify_split(a.prepared)
    # Fixed before reading predictions; no test images or labels enter timing.
    records = [r for r in rows if r["split"] == "val"][:64]
    directory = download_model("streetclip", a.models_root)
    model = CLIPModel.from_pretrained(directory, local_files_only=True).cuda().eval().requires_grad_(False)
    processor = CLIPProcessor.from_pretrained(directory, local_files_only=True)
    text = processor(text=["A Street View photo in " + name + "." for name in labels],
                     return_tensors="pt", padding=True).to("cuda")
    loader = DataLoader(RawImages(a.data_root, records), batch_size=8,
                        shuffle=False, num_workers=2, collate_fn=collate_images)
    with torch.inference_mode():
        features = model.get_text_features(**text)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
        features = torch.nn.functional.normalize(features, dim=1)
        torch.cuda.synchronize()
        began = time.monotonic()
        count = 0
        for images, indices in loader:
            pixels = processor(images=[mask_interface(x) for x in images], return_tensors="pt")["pixel_values"].cuda()
            values = model.get_image_features(pixel_values=pixels)
            if not isinstance(values, torch.Tensor):
                values = values.pooler_output
            (torch.nn.functional.normalize(values, dim=1) @ features.T).topk(5, dim=1)
            count += len(indices)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - began
    result = {"validation_only": True, "samples": count, "batch_size": 8,
              "seconds_including_image_read_hash_preprocess_and_encoder": elapsed,
              "projected_test_seconds_with_8x_safety_and_30min_overhead": project_runtime(elapsed, count),
              "model": MODELS["streetclip"], "gpu": torch.cuda.get_device_name(0),
              "manifest_sha256": summary["manifest_sha256"],
              "no_test_based_selection": True, "inference_recipe_changed": False}
    save(a.output, result)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
