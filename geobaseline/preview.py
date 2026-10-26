"""Make before/after previews so UI masks can be checked visually."""
from __future__ import annotations

import argparse
from pathlib import Path
import random

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .io import load_prepared
from .preprocessing import prepare_image
from .train import load_config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--prepared", required=True)
    parser.add_argument("--config", default="configs/t4x2.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()
    _, records, _, _ = load_prepared(args.prepared)
    records = [row for row in records if row["split"] == "train"]
    config = load_config(args.config)
    # Force the alternate aspect ratio into the preview if it exists.
    shuffled = sorted(records, key=lambda r: r["relative_path"])
    random.Random(406).shuffle(shuffled)
    narrow = [r for r in shuffled if int(r["width"]) / int(r["height"]) < 1.8]
    selected = (narrow[:1] + [r for r in shuffled if r not in narrow[:1]])[:args.limit]
    sheet = Image.new("RGB", (1024, 284 * len(selected)), "#eceff2")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=15)
    for i, row in enumerate(selected):
        with Image.open(Path(args.data_root) / row["relative_path"]) as image:
            before = ImageOps.pad(image.convert("RGB"), (512, 256), color="#777777")
            after = prepare_image(image, config["width"], config["height"], config["mask_ui"])
            after = ImageOps.pad(after, (512, 256), color="#777777")
        sheet.paste(before, (0, i * 284 + 28))
        sheet.paste(after, (512, i * 284 + 28))
        draw.text((8, i * 284 + 5), f"{row['label']} | original", font=font, fill="black")
        draw.text((520, i * 284 + 5), "masked + resized + padded", font=font, fill="black")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(output)
    print(f"Saved {len(selected)} previews to {output}")


if __name__ == "__main__":
    main()

