"""Screen the fixed split for near-identical views and inspect JPEG metadata."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from geobaseline.io import load_prepared, save_csv, save_json
from geobaseline.preprocessing import NARROW_UI, WIDE_UI, mask_interface


def fingerprint(task):
    root, row = task
    with Image.open(root / row['relative_path']) as image:
        exif = image.getexif()
        gps = exif.get_ifd(34853) if 34853 in exif else {}
        xmp = image.info.get('xmp') or image.info.get('XML:com.adobe.xmp')
        timestamp = bool(306 in exif or 36867 in exif.get_ifd(34665))
        panorama_metadata = bool(xmp and any(k in str(xmp).casefold() for k in ('gpano:', 'panoid', 'panoramaid')))
        image.draft('RGB', (160, 96))
        image = ImageOps.exif_transpose(image).convert('RGB')
    thumbnail = np.asarray(mask_interface(image).resize((128, 64), Image.Resampling.BILINEAR))
    gray = cv2.cvtColor(thumbnail, cv2.COLOR_RGB2GRAY)
    low = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    coeffs = low[:8, :8].ravel()[1:]
    bits = coeffs > np.median(coeffs)
    hashed = int.from_bytes(np.packbits(bits).tobytes(), 'big')
    return hashed, thumbnail, bool(exif), bool(gps.get(2) and gps.get(4)), bool(xmp), panorama_metadata, timestamp


def close_hash_pairs(hashes):
    """Find all Hamming distance <= 7 using four 16-bit bands."""
    indexes = [defaultdict(list) for _ in range(4)]
    for i, value in enumerate(hashes):
        candidates = set()
        for k, index in enumerate(indexes):
            band = (value >> (16 * k)) & 65535
            candidates.update(index.get(band, ()))
            for bit in range(16):
                candidates.update(index.get(band ^ (1 << bit), ()))
            index[band].append(i)
        for j in sorted(candidates):
            distance = (value ^ hashes[j]).bit_count()
            if distance <= 7:
                yield j, i, distance


def active_pixels(wide):
    mask = np.ones((64, 128), dtype=bool)
    for x0, y0, x1, y1 in WIDE_UI if wide else NARROW_UI:
        left, top = max(0, int(128 * x0) - 2), max(0, int(64 * y0) - 2)
        right, bottom = min(128, int(128 * x1) + 3), min(64, int(64 * y1) + 3)
        mask[top:bottom, left:right] = False
    return mask


def image_agreement(a, b, scene):
    aa, bb = a.astype(np.float32), b.astype(np.float32)
    mae = float(np.abs(aa[scene] - bb[scene]).mean() / 255)
    a_gray = cv2.cvtColor(aa, cv2.COLOR_RGB2GRAY)[scene]
    b_gray = cv2.cvtColor(bb, cv2.COLOR_RGB2GRAY)[scene]
    contrast = float(min(a_gray.std(), b_gray.std()))
    a_gray -= a_gray.mean()
    b_gray -= b_gray.mean()
    denominator = float(np.linalg.norm(a_gray) * np.linalg.norm(b_gray))
    corr = float(np.dot(a_gray, b_gray) / denominator) if denominator > 0 else 0.
    return mae, corr, contrast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data-root', 'prepared', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    args = parser.parse_args()
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError('Choose an empty audit output directory')
    args.output.mkdir(parents=True, exist_ok=True)
    _, rows, _, dataset = load_prepared(args.prepared)
    paths = [p for p in args.data_root.rglob('*') if p.is_file() and p.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.webp'}]
    hashes, metadata = [], Counter()
    thumbs = np.empty((len(rows), 64, 128, 3), dtype=np.uint8)
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        # Limit outstanding decoded thumbnails on Python versions without map(buffersize).
        for start in range(0, len(rows), 512):
            batch = rows[start:start + 512]
            for i, result in enumerate(pool.map(fingerprint, ((args.data_root, r) for r in batch)), start):
                hashed, thumb, *flags = result
                hashes.append(hashed)
                thumbs[i] = thumb
                metadata.update(name for name, yes in zip(('exif', 'gps_coordinates', 'xmp', 'panorama_tags', 'timestamp'), flags) if yes)
            if start % 5120 == 0:
                print(f'Fingerprinted {len(hashes)}/{len(rows)}', flush=True)

    pairs, index_pairs = [], []
    masks = {wide: active_pixels(wide) for wide in (True, False)}
    for i, j, distance in close_hash_pairs(hashes):
        a, b = rows[i], rows[j]
        scene = masks[int(a['width']) / int(a['height']) >= 1.8] & masks[int(b['width']) / int(b['height']) >= 1.8]
        mae, corr, contrast = image_agreement(thumbs[i], thumbs[j], scene)
        strong = mae <= .045 and corr >= .98 and contrast >= 8
        pairs.append({'image_a': a['relative_path'], 'image_b': b['relative_path'],
                      'label_a': a['label'], 'label_b': b['label'], 'split_a': a['split'],
                      'split_b': b['split'], 'hamming': distance, 'rgb_mae': mae,
                      'gray_correlation': corr, 'scene_gray_std_min': contrast, 'high_agreement': strong})
        if strong:
            index_pairs.append((i, j))
    fields = ('image_a', 'image_b', 'label_a', 'label_b', 'split_a', 'split_b',
              'hamming', 'rgb_mae', 'gray_correlation', 'scene_gray_std_min', 'high_agreement')
    save_csv(args.output / 'candidate_pairs.csv', pairs, fields)
    strong_pairs = [r for r in pairs if r['high_agreement']]
    crossing = [r for r in strong_pairs if r['split_a'] != r['split_b']]
    save_csv(args.output / 'cross_split_high_agreement.csv', crossing, fields)

    # Visual clusters support a sensitivity split; a cluster is not a verified location.
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in index_pairs:
        if rows[i]['label'] == rows[j]['label']:
            a, b = find(i), find(j)
            parent[max(a, b)] = min(a, b)
    cluster_sizes = Counter(find(i) for i in range(len(rows)))
    group_rows = [{'relative_path': row['relative_path'], 'group_id': f'visual_{find(i):06d}'}
                  for i, row in enumerate(rows) if cluster_sizes[find(i)] > 1]
    save_csv(args.output / 'visual_groups.csv', group_rows, ['relative_path', 'group_id'])
    report = {'images': len(rows), 'manifest_sha256': dataset['manifest_sha256'],
              'image_metadata': {k: metadata[k] for k in ('exif', 'gps_coordinates', 'xmp', 'panorama_tags', 'timestamp')},
              'sidecars': [p.relative_to(args.data_root).as_posix() for p in sorted(paths)],
              'phash_candidates': len(pairs), 'high_agreement_pairs': len(strong_pairs),
              'high_agreement_cross_split_pairs': len(crossing),
              'high_agreement_train_test_pairs': sum({r['split_a'], r['split_b']} == {'train', 'test'} for r in crossing),
              'high_agreement_cross_label_pairs': sum(r['label_a'] != r['label_b'] for r in strong_pairs),
              'same_label_train_test_pairs': sum(r['label_a'] == r['label_b'] and {r['split_a'], r['split_b']} == {'train', 'test'} for r in crossing),
              'visual_clusters': sum(n > 1 for n in cluster_sizes.values()),
              'clustered_images': len(group_rows), 'largest_visual_cluster': max(cluster_sizes.values()),
              'limits': 'pHash <= 7 on masked thumbnails; high agreement on non-UI pixels requires RGB MAE <= .045, '
                        'gray correlation >= .98 and grayscale std >= 8 on both images. '
                        'Tests aligned near copies; wide viewpoint changes and geographic separation require other evidence.'}
    save_json(args.output / 'summary.json', report)
    print(report, flush=True)


if __name__ == '__main__':
    main()
