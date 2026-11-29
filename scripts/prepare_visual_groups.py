"""Create a second split from a verified manifest and visual candidate groups."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from shutil import copyfile

from geobaseline.io import file_sha256, load_prepared, save_csv, save_json
from geobaseline.prepare import MANIFEST_FIELDS, allocate_groups, assign_groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'groups', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() == args.prepared.resolve() or (args.output.exists() and any(args.output.iterdir())):
        raise ValueError('Use a new output directory')
    labels, rows, support, original = load_prepared(args.prepared)
    assign_groups(rows, args.groups)
    classes = defaultdict(list)
    for row in rows:
        classes[row['label']].append(row)
    for label, support_row in zip(labels, support):
        items = classes[label]
        groups = {r['group_id'] for r in items}
        assignments = allocate_groups(groups, original['seed'] + int(support_row['label_id']),
                                      original['val_fraction'], original['test_fraction'])
        for row in items:
            row['split'] = assignments[row['group_id']]
        counts = Counter(row['split'] for row in items)
        n = len(groups)
        support_row.update({s: counts[s] for s in ('train', 'val', 'test')}, groups=n,
                           policy='train_only' if n == 1 else 'train_test_only' if n == 2 else 'train_val_test')
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / 'manifest.csv', rows, MANIFEST_FIELDS)
    save_csv(args.output / 'class_support.csv', support, list(support[0]))
    for name in ('labels.json', 'duplicates.csv', 'image_errors.csv'):
        copyfile(args.prepared / name, args.output / name)
    report = dict(original, grouping='SHA256 + same-label high-agreement visual candidate groups',
                  geographic_independence_verified=False, source_manifest_sha256=original['manifest_sha256'],
                  visual_groups_sha256=file_sha256(args.groups),
                  limitation='Visual similarity groups cover aligned near copies, not geographic or panorama IDs.',
                  split_counts=dict(Counter(r['split'] for r in rows)),
                  class_coverage={s: sum(int(r[s]) > 0 for r in support) for s in ('train','val','test')},
                  manifest_sha256=file_sha256(args.output / 'manifest.csv'),
                  support_sha256=file_sha256(args.output / 'class_support.csv'))
    save_json(args.output / 'summary.json', report)
    load_prepared(args.output)  # Verify that no group crosses splits.
    print(report, flush=True)


if __name__ == '__main__':
    main()
