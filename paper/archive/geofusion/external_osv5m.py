"""Pinned OSV-5M test download and country metadata; never execute dataset code."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import zipfile

import requests

from geobaseline.io import file_sha256, load_json, save_csv
from .residual_cache import atomic_json


REPO = 'osv5m/osv5m'
REVISION = 'cff33609b56b54d8743b7ee7a416eb8433e9a681'
FILES = {
 'test.csv': (116469997, '50c1226ece0cf2dd22f1047b495c18fdae61fba5626345967e6afce3390fadfc'),
 'images/test/00.zip': (2251257459, 'a04c58c2b79efe74b44b8e4d452cee863794607628c87c44fae26eb4e72bab2a'),
 'images/test/01.zip': (2239571110, '543465a6317dbef143083db750de76d16921a13a0654a6580dda4d62e60e73ab'),
 'images/test/02.zip': (2236820013, '0759a3acc6ac61de7dd1f025c54200fcb9aa72cb68a71d76d5002fe16d2bd183'),
 'images/test/03.zip': (2246080815, '54d4d3ba176a6cbc8fe822df37060bf5a82387806e1ae7c2ce3e7ec999ab3dbc'),
 'images/test/04.zip': (453288134, 'd02a400185f093369480905abb0fa040bac4ce0240c20d7e294faa4b95bb01c1'),
}

# Explicit ISO-3166 mappings, including separately trained territory labels.
# No fuzzy merging (e.g. Kosovo -> Serbia or an overseas territory -> France).
ISO_LABEL = dict(line.split('|') for line in '''AX|Aland
AL|Albania
AS|American Samoa
AD|Andorra
AQ|Antarctica
AR|Argentina
AM|Armenia
AU|Australia
AT|Austria
BD|Bangladesh
BY|Belarus
BE|Belgium
BM|Bermuda
BT|Bhutan
BO|Bolivia
BW|Botswana
BR|Brazil
BG|Bulgaria
KH|Cambodia
CA|Canada
CL|Chile
CN|China
CO|Colombia
CR|Costa Rica
HR|Croatia
CW|Curacao
CZ|Czechia
DK|Denmark
DO|Dominican Republic
EC|Ecuador
EG|Egypt
EE|Estonia
SZ|Eswatini
FO|Faroe Islands
FI|Finland
FR|France
DE|Germany
GH|Ghana
GI|Gibraltar
GR|Greece
GL|Greenland
GU|Guam
GT|Guatemala
HK|Hong Kong
HU|Hungary
IS|Iceland
IN|India
ID|Indonesia
IQ|Iraq
IE|Ireland
IM|Isle of Man
IL|Israel
IT|Italy
JP|Japan
JE|Jersey
JO|Jordan
KE|Kenya
KG|Kyrgyzstan
LA|Laos
LV|Latvia
LB|Lebanon
LS|Lesotho
LT|Lithuania
LU|Luxembourg
MO|Macao
MG|Madagascar
MY|Malaysia
MT|Malta
MQ|Martinique
MX|Mexico
MC|Monaco
MN|Mongolia
ME|Montenegro
MZ|Mozambique
MM|Myanmar
NP|Nepal
NL|Netherlands
NZ|New Zealand
NG|Nigeria
MK|North Macedonia
MP|Northern Mariana Islands
NO|Norway
PK|Pakistan
PS|Palestine
PY|Paraguay
PE|Peru
PH|Philippines
PN|Pitcairn Islands
PL|Poland
PT|Portugal
PR|Puerto Rico
QA|Qatar
RE|Reunion
RO|Romania
RU|Russia
SM|San Marino
SN|Senegal
RS|Serbia
SG|Singapore
SK|Slovakia
SI|Slovenia
ZA|South Africa
GS|South Georgia and South Sandwich Islands
KR|South Korea
SS|South Sudan
ES|Spain
LK|Sri Lanka
SJ|Svalbard and Jan Mayen
SE|Sweden
CH|Switzerland
TW|Taiwan
TZ|Tanzania
TH|Thailand
TN|Tunisia
TR|Turkey
VI|US Virgin Islands
UG|Uganda
UA|Ukraine
AE|United Arab Emirates
GB|United Kingdom
US|United States
UY|Uruguay
VE|Venezuela
VN|Vietnam'''.splitlines())


def download_file(name, root, *, session=None):
    size, digest = FILES[name]
    target = root/name
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        if target.stat().st_size != size or file_sha256(target) != digest:
            raise ValueError('Downloaded source file changed: '+str(target))
        return target
    session = session or requests.Session()
    temporary = target.with_name(target.name+'.part')
    url = f'https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{name}'
    for attempt in range(8):
        done = temporary.stat().st_size if temporary.exists() else 0
        if done > size:
            raise ValueError('Partial download larger than source')
        if done == size:
            break
        try:
            # A fresh redirect avoids reusing an expired signed CDN URL.
            with session.get(url, headers={'Range': f'bytes={done}-'} if done else {},
                             stream=True, timeout=(30, 120)) as response:
                response.raise_for_status()
                if done and response.status_code == 206:
                    if not response.headers.get('Content-Range', '').startswith(f'bytes {done}-'):
                        raise ValueError('Server resumed at a different byte offset')
                    mode = 'ab'
                elif response.status_code == 200:
                    mode = 'wb'
                else:
                    raise ValueError('Unexpected source HTTP status')
                with temporary.open(mode) as handle:
                    for block in response.iter_content(4*1024*1024):
                        if block:
                            handle.write(block)
            if temporary.stat().st_size == size:
                break
        except (requests.RequestException, OSError):
            if attempt == 7:
                raise
            time.sleep(min(2**attempt, 30))
    if temporary.stat().st_size != size or file_sha256(temporary) != digest:
        raise ValueError('Source download size/SHA256 verification failed: '+name)
    temporary.replace(target)
    print(json.dumps({'stage': 'download_verified', 'file': name, 'bytes': size}), flush=True)
    return target


def read_metadata(path):
    with path.open(encoding='utf-8', newline='') as handle:
        records = list(csv.DictReader(handle))
    ids = [r['id'] for r in records]
    if len(set(ids)) != len(ids) or any(not value.isdigit() for value in ids):
        raise ValueError('OSV metadata has invalid/duplicate image IDs')
    return records


def write_metadata_summary(source, labels):
    from collections import Counter
    if set(labels) != set(ISO_LABEL.values()) or len(labels) != 124:
        raise ValueError('ISO mapping must match the exact trained 124 labels')
    records = read_metadata(source/'test.csv')
    if len(records) != 210122:
        raise ValueError('Pinned OSV test has an unexpected image count')
    counts = Counter(r['country'].strip().upper() for r in records)
    report = {'repo_id': REPO, 'revision': REVISION, 'license_card': 'CC-BY-SA-4.0',
              'test_images': len(records), 'country_codes': len(counts),
              'mapped_images': sum(n for code, n in counts.items() if code in ISO_LABEL),
              'mapped_labels': sum(code in ISO_LABEL for code in counts),
              'country_counts': dict(sorted(counts.items())),
              'unknown_country_counts': {c: n for c, n in sorted(counts.items()) if c not in ISO_LABEL},
              'prediction_labels': labels, 'image_data_used_to_choose_protocol': False,
              'test_metrics_used_to_choose_protocol': False}
    atomic_json(source/'metadata_summary.json', report)
    atomic_json(source/'iso_to_training_labels.json', ISO_LABEL)
    return report


def extract_images(source, records):
    wanted = {r['id'] for r in records if r['country'].strip().upper() in ISO_LABEL}
    output = source/'images_selected'
    output.mkdir(parents=True, exist_ok=True)
    inventory = []
    seen = set()
    for name in FILES:
        if not name.endswith('.zip'):
            continue
        path = source/name
        if file_sha256(path) != FILES[name][1]:
            raise ValueError('Archive checksum changed')
        with zipfile.ZipFile(path) as archive:
            for entry in archive.infolist():
                if entry.is_dir():
                    continue
                # Ignore directory layout, but accept only an integer-named JPEG.
                basename = Path(entry.filename).name
                stem = Path(basename).stem
                if stem not in wanted:
                    continue
                if Path(basename).suffix.lower() not in ('.jpg', '.jpeg', '.png') or entry.file_size > 20*1024*1024:
                    raise ValueError('Unexpected image archive member')
                if stem in seen:
                    raise ValueError('Duplicate image ID across OSV shards')
                seen.add(stem)
                target = output/(stem+'.jpg')
                data = archive.read(entry)
                digest = hashlib.sha256(data).hexdigest()
                if target.exists():
                    if file_sha256(target) != digest:
                        raise ValueError('Extracted image differs from pinned archive')
                else:
                    temporary = target.with_suffix('.tmp')
                    temporary.write_bytes(data)
                    temporary.replace(target)
                inventory.append({'id': stem, 'relative_path': 'images_selected/'+target.name,
                                  'sha256': digest, 'archive': name})
        print(json.dumps({'stage': 'extract', 'archive': name, 'images': len(seen)}), flush=True)
    if seen != wanted:
        raise ValueError(f'OSV selected image coverage incomplete: missing={len(wanted-seen)}')
    save_csv(source/'extraction_inventory.csv', sorted(inventory, key=lambda r: r['id']), list(inventory[0]))
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--metadata-only', action='store_true')
    parser.add_argument('--download-only', action='store_true')
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if args.metadata_only and name != 'test.csv':
            continue
        download_file(name, args.root)
        if name == 'test.csv':
            report = write_metadata_summary(args.root, load_json(args.labels))
            print(json.dumps({'stage': 'metadata_verified', **{k:v for k,v in report.items()
                if k in ('test_images','country_codes','mapped_images','mapped_labels')}}), flush=True)
    if not args.metadata_only:
        atomic_json(args.root/'downloads_verified.json', {'repo_id': REPO, 'revision': REVISION,
            'files': {n: {'bytes': v[0], 'sha256': v[1]} for n,v in FILES.items()}})
    if not args.metadata_only and not args.download_only:
        records = read_metadata(args.root/'test.csv')
        inventory = extract_images(args.root, records)
        atomic_json(args.root/'download_complete.json', {'repo_id': REPO, 'revision': REVISION,
            'files': {n: {'bytes': v[0], 'sha256': v[1]} for n,v in FILES.items()},
            'extracted_images': len(inventory), 'inventory_sha256': file_sha256(args.root/'extraction_inventory.csv')})


if __name__ == '__main__':
    main()
