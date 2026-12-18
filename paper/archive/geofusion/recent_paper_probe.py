"""Time the exact paper backend on validation before admitting full test."""
import argparse
import json
from pathlib import Path
import time

from .paper_campaign import save
from .recent_paper_short_job import forecast_seconds


def validation_rows(rows, count=64):
    # Include the largest inputs and a spread of sizes; selected before inference.
    ordered = sorted((r for r in rows if r['split'] == 'val'),
                     key=lambda r: (int(r['width']) * int(r['height']), r['relative_path']))
    high = ordered[-count // 2:]
    rest = ordered[:-count // 2]
    spread = [rest[i * (len(rest) - 1) // (count // 2 - 1)] for i in range(count // 2)]
    return spread + high


def main():
    import torch
    from geobaseline.preprocessing import mask_interface
    from .foundation_cache import RawImages
    from .geobench_train import verify_split
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True, type=Path)
    p.add_argument('--key', required=True, choices=('plonk', 'gaea'))
    a = p.parse_args()
    c = json.loads(a.config.read_text())
    task = next(t for t in c['tasks'] if t['key'] == a.key)
    if not torch.cuda.is_available():
        raise RuntimeError('Use the allocated MIG for timing')
    torch.set_num_threads(2)
    labels, rows, support, summary = verify_split(Path(c['prepared']))
    selected = validation_rows(rows)
    images = RawImages(c['data_root'], selected)
    spec = json.loads(Path(task['spec']).read_text())
    loading_began = time.monotonic()
    if a.key == 'plonk':
        from .geobench_gps import CountryMapper, create_plonk
        mapper = CountryMapper(Path(task['geometry']), labels, spec['geometry_sha256'])
        predict = create_plonk(spec, Path(task['official']), Path(task['weights']), mapper, task['streetclip'])
        proof = {'official_revision': spec['official_revision'], 'gps_samples': 64, 'flow_steps': 80}
    else:
        from .geopaper_runtime import ModernHF
        runner = ModernHF(spec, Path(task['models_root']))
        predict = lambda image, index: runner.native(image, 406 + index)
        proof = runner.proof
    torch.cuda.synchronize()
    loading = time.monotonic() - loading_began
    per_image = []
    for i, row in enumerate(selected):
        began = time.monotonic()
        prediction, detail = predict(mask_interface(images[i][0]), i)
        torch.cuda.synchronize()
        per_image.append(time.monotonic() - began)
    out = Path(c['output']) / a.key
    result = {'validation_only': True, 'samples': len(selected),
              'selection': '32 largest validation images plus 32 area-quantile validation images',
              'manifest_sha256': summary['manifest_sha256'], 'loading_seconds': loading,
              'per_image_seconds': per_image,
              'conservative_full_test_seconds': forecast_seconds(per_image),
              'projection': '2x 95th-percentile validation time per image x 7504, plus 30 minutes',
              'gpu': torch.cuda.get_device_name(0), 'no_recipe_reduction_to_fit_budget': True,
              'validation_paths': [r['relative_path'] for r in selected]}
    save(out / 'loading_proof.json', proof)
    save(out / 'validation_timing.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
