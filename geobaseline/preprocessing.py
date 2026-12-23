"""Conservative UI masks and aspect-preserving resize shared by every split."""
from __future__ import annotations

from PIL import Image, ImageDraw, ImageOps

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
FILL = tuple(round(255 * value) for value in MEAN)
PREPROCESSING_VERSION = 1

# Normalized rectangles (x0, y0, x1, y1). Chosen from inspected screenshots.
# Two viewport shapes occur in this dataset. These are approximate masks,
# especially for navigation overlays; inspect previews before a long run.
WIDE_UI = (
    (0.81, 0.00, 1.00, 0.13),   # score panel
    (0.81, 0.66, 1.00, 1.00),   # minimap and guess button
    (0.00, 0.54, 0.05, 1.00),   # left controls
    (0.25, 0.64, 0.59, 0.90),   # navigation arrows / pointer on road
    (0.00, 0.98, 1.00, 1.00),   # footer
)
NARROW_UI = (
    (0.72, 0.00, 1.00, 0.13),
    (0.80, 0.77, 1.00, 1.00),
    (0.00, 0.54, 0.08, 1.00),
    (0.30, 0.73, 0.65, 0.90),
    (0.00, 0.98, 1.00, 1.00),
)


def mask_interface(image):
    image = image.copy()
    draw = ImageDraw.Draw(image)
    boxes = WIDE_UI if image.width / image.height >= 1.8 else NARROW_UI
    for x0, y0, x1, y1 in boxes:
        left, top = int(x0 * image.width), int(y0 * image.height)
        right, bottom = min(image.width - 1, int(x1 * image.width) - 1), min(image.height - 1, int(y1 * image.height) - 1)
        draw.rectangle((left, top, right, bottom), fill=FILL)
    return image


def overlapping_tiles(image):
    """Four deterministic 65% views with 30% overlap in each axis."""
    w, h = image.size
    return [image.crop((round(x * w), round(y * h), round((x + .65) * w), round((y + .65) * h)))
            for y in (0., .35) for x in (0., .35)]


def prepare_image(image, width=512, height=256, mask_ui=True):
    if width < 32 or height < 32:
        raise ValueError("Input width and height must be at least 32.")
    image = ImageOps.exif_transpose(image).convert("RGB")
    if mask_ui:
        image = mask_interface(image)
    resized = ImageOps.contain(image, (width, height), method=Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), FILL)
    canvas.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return canvas

