"""Deterministic road *cues*, not a supervised lane segmentation model."""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw

from geobaseline.preprocessing import WIDE_UI, NARROW_UI

ROAD_VERSION = 1
ROAD_NAMES = (
    [f"{region}_{kind}_density" for region in ("all", "left", "center", "right")
     for kind in ("white", "yellow", "edge")]
    + [f"line_angle_{i}" for i in range(8)]
    + ["line_length_density", "line_count_scaled", "left_slanted_fraction",
       "right_slanted_fraction", "horizontal_fraction", "vertical_fraction",
       "white_yellow_ratio", "marking_found", "roi_fraction"]
)
ROAD_DIM = len(ROAD_NAMES)


def valid_scene_mask(size):
    """Exclude UI plus its boundaries, rather than interpreting fill as paint."""
    w, h = size
    image = Image.new("L", size, 255)
    draw = ImageDraw.Draw(image)
    for x0, y0, x1, y1 in (WIDE_UI if w / h >= 1.8 else NARROW_UI):
        draw.rectangle((int(x0*w), int(y0*h), int(x1*w), int(y1*h)), fill=0)
    mask = np.asarray(image)
    return cv2.erode(mask, np.ones((5, 5), np.uint8))


def extract_road(image, diagnostics=False):
    rgb = np.asarray(image.convert("RGB").resize((640, 320), Image.Resampling.BILINEAR))
    h, w = rgb.shape[:2]
    scene = cv2.resize(valid_scene_mask(image.size), (w, h), interpolation=cv2.INTER_NEAREST)
    roi = np.zeros((h, w), np.uint8)
    cv2.fillPoly(roi, [np.array([(int(.08*w), h-1), (int(.36*w), int(.48*h)),
                               (int(.64*w), int(.48*h)), (int(.92*w), h-1)])], 255)
    roi = cv2.bitwise_and(roi, scene)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    white = cv2.inRange(hsv, np.array([0, 0, 165]), np.array([179, 75, 255]))
    yellow = cv2.inRange(hsv, np.array([15, 75, 80]), np.array([40, 255, 255]))
    kernel = np.ones((3, 3), np.uint8)
    masks = []
    for mask in (white, yellow):
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        masks.append(cv2.bitwise_and(mask, roi))
    white, yellow = masks
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 60, 150)
    edges = cv2.bitwise_and(edges, roi)
    paint = cv2.bitwise_or(white, yellow)
    # Lines must be adjacent to candidate paint; general road texture is not a lane.
    candidate_edges = cv2.bitwise_and(edges, cv2.dilate(paint, kernel))
    lines = cv2.HoughLinesP(candidate_edges, 1, np.pi/180, threshold=15,
                            minLineLength=15, maxLineGap=12)
    segments = np.empty((0, 4), np.int32) if lines is None else lines.reshape(-1, 4)
    features = []
    for low, high in ((0, w), (0, w//3), (w//3, 2*w//3), (2*w//3, w)):
        denominator = max(1, np.count_nonzero(roi[:, low:high]))
        features.extend(np.count_nonzero(m[:, low:high]) / denominator
                        for m in (white, yellow, edges))
    if len(segments):
        delta = segments[:, 2:4] - segments[:, :2]
        lengths = np.linalg.norm(delta, axis=1)
        angles = (np.arctan2(delta[:, 1], delta[:, 0]) + np.pi/2) % np.pi - np.pi/2
        hist, _ = np.histogram(angles, bins=8, range=(-np.pi/2, np.pi/2), weights=lengths)
        hist = hist / max(float(hist.sum()), 1.)
        fractions = [np.mean((angles < -.2) & (angles > -1.35)),
                     np.mean((angles > .2) & (angles < 1.35)),
                     np.mean(np.abs(angles) <= .2), np.mean(np.abs(angles) >= 1.35)]
    else:
        lengths, hist, fractions = np.array([0.]), np.zeros(8), [0.]*4
    nwhite, nyellow = np.count_nonzero(white), np.count_nonzero(yellow)
    features.extend(hist.tolist())
    features.extend([min(float(lengths.sum()) / max(np.count_nonzero(roi), 1), 1.),
                     min(len(segments) / 100., 1.), *fractions,
                     nwhite / max(nwhite + nyellow, 1),
                     float(len(segments) > 0 and nwhite + nyellow >= 30),
                     np.count_nonzero(roi) / (h*w)])
    features = np.asarray(features, np.float32)
    assert features.shape == (ROAD_DIM,) and np.isfinite(features).all()
    if diagnostics:
        return features, {"roi": roi, "white": white, "yellow": yellow,
                          "edges": candidate_edges, "segments": segments, "rgb": rgb}
    return features
