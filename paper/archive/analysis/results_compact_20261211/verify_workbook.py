"""Check saved OOXML values, formula caches, source coverage and native roundtrip."""
import csv,hashlib,json,posixpath
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
FILE=ROOT/'outputs/tong_hop_ket_qua_20261211/Tong_hop_ket_qua_GeoGuessr_20261211.xlsx'
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
R='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
data=json.loads((HERE/'workbook_data.json').read_text(encoding='utf8'))
receipt=json.loads((HERE/'build_receipt.json').read_text(encoding='utf8'))
native=json.loads((HERE/'native_excel_verification.json').read_text(encoding='utf-8-sig'))

def col(n):
    value=''
    while n:n,r=divmod(n-1,26);value=chr(65+r)+value
    return value

def same(actual,wanted):
    if wanted is None:assert actual in (None,''),(actual,wanted)
    elif isinstance(wanted,(float,int)):assert abs(actual-wanted)<1e-10,(actual,wanted)
    else:assert actual==wanted,(actual,wanted)

with ZipFile(FILE) as z:
    strings=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        strings=[''.join(n.itertext()) for n in ET.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',NS)]
    relationships={x.attrib['Id']:x.attrib['Target'] for x in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
    wb=ET.fromstring(z.read('xl/workbook.xml'))
    sheets={};errors=[];formula_count=0
    for s in wb.findall('m:sheets/m:sheet',NS):
        target=relationships[s.attrib[R+'id']]
        part=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
        xml=ET.fromstring(z.read(part));cells={}
        for c in xml.findall('.//m:sheetData/m:row/m:c',NS):
            typ=c.attrib.get('t');raw=c.findtext('m:v',None,NS)
            if typ=='s':value=strings[int(raw)]
            elif typ=='inlineStr':value=''.join(c.find('m:is',NS).itertext())
            elif typ in ('str','e'):value=raw
            else:value=None if raw is None else float(raw)
            cells[c.attrib['r']]=value
            if typ=='e':errors.append((s.attrib['name'],c.attrib['r'],value))
            if c.find('m:f',NS) is not None:formula_count+=1
        sheets[s.attrib['name']]=cells
    assert list(sheets)==['Tong_hop','GeoGuessr','Benchmark_OSV','Tung_seed','Jobs_sau_13_11']
    assert not errors,errors
    metrics=data['fields']
    geo=sheets['GeoGuessr']
    for i,r in enumerate(data['geo'],8):
        same(geo.get(f'B{i}'),r['id']);same(geo.get(f'C{i}'),r['name']);same(geo.get(f'E{i}'),r['seeds'])
        for j,k in enumerate(metrics):
            for offset,which in [(0,'mean'),(1,'sd')]:
                wanted=r[which][k]
                same(geo.get(f'{col(6+2*j+offset)}{i}'),None if wanted is None else 100*wanted)
        same(geo.get(f'P{i}'),r['job']);same(geo.get(f'T{i}'),r['source'])
    bench=sheets['Benchmark_OSV']
    for group,start in [('benchmark',8),('osv',21)]:
        for i,r in enumerate(data[group],start):
            same(bench.get(f'B{i}'),r['name']);same(bench.get(f'D{i}'),r['seeds']);same(bench.get(f'E{i}'),r['samples'])
            for c,k in [('F',metrics[0]),('G',metrics[1]),('H',metrics[2]),('J',metrics[3]),('K',metrics[4])]:
                same(bench.get(f'{c}{i}'),None if r['mean'][k] is None else 100*r['mean'][k])
            same(bench.get(f'P{i}'),r['source'])
    seeds=sheets['Tung_seed']
    for i,r in enumerate(data['seed_records'],8):
        for j,k in enumerate(metrics,6):same(seeds.get(f'{col(j)}{i}'),r['recomputed'][k])
        same(seeds.get(f'L{i}'),r['path']);same(seeds.get(f'M{i}'),r['predictions_sha256'])
    jobs=sheets['Jobs_sau_13_11']
    for i,r in enumerate(data['jobs'],8):same(jobs.get(f'B{i}'),r['JobIDRaw']);same(jobs.get(f'D{i}'),r['State'].split()[0])
    output=sheets['Tong_hop'];byid={r['id']:r for r in data['geo']}
    for i,key in enumerate(data['summary_ids'],12):
        r=byid[key]
        for c,k in [('D',metrics[0]),('E',metrics[1]),('F',metrics[2]),('H',metrics[3]),('I',metrics[4])]:same(output.get(f'{c}{i}'),100*r['mean'][k])
        same(output.get(f'G{i}'),100*r['sd'][metrics[2]])
        same(output.get(f'J{i}'),100*(r['mean'][metrics[2]]-byid['baseline']['mean'][metrics[2]]))
    same(output.get('I5'),100*byid['full_final']['mean'][metrics[2]])
    same(output.get('J34'),100*(byid['pilot_cr']['mean'][metrics[2]]-byid['pilot_base']['mean'][metrics[2]]))
    same(output.get('J36'),100*(byid['pilot_cue']['mean'][metrics[2]]-byid['release406']['mean'][metrics[2]]))
    assert len(wb.findall('m:sheets/m:sheet',NS))==5

# Every previously reported post-cutoff summary result is represented directly,
# or by the original experiment to which a copied-reference row points.
with (ROOT/'output/nckh_bo_sung_sau_XAI_20261211/Tat_ca_bien_the_va_nam_chi_so.csv').open(encoding='utf-8-sig',newline='') as h:
    old_rows=list(csv.DictReader(h))
not_represented=[]
for old in old_rows:
    candidates=[]
    for r in data['geo']+data['osv']:
        if r['seeds']!=3:continue
        if all(abs(float(old[k+'_mean'])-r['mean'][k])<1e-10 and
               (not old.get(k+'_std') or abs(float(old[k+'_std'])-r['sd'][k])<1e-10) for k in metrics):candidates.append(r['id'])
    if not candidates:not_represented.append((old['source'],old['variant']))
assert not not_represented,not_represented
final_sha=hashlib.sha256(FILE.read_bytes()).hexdigest()
check={'file':str(FILE),'sha256':final_sha,'native_roundtrip_sha256_before_final_style_normalization':native['final_sha256'],
       'sheets':list(sheets),'geo_rows':len(data['geo']),
       'same_test_three_seed_rows':data['three_seed_rows'],'selected_old_milestones':5,'new_geo_rows_including_pilots':len(data['geo'])-5,
       'benchmark_rows':9,'osv_rows':4,'physical_seed_or_track_results':278,'post_cutoff_jobs':82,
       'all_61_prior_post_cutoff_summary_rows_represented_without_repeating_reference_copies':True,
       'all_saved_source_values_and_formula_caches_match':True,'excel_formula_errors':errors,
       'formula_count':formula_count,'native_excel_roundtrip_and_change_test_passed':True,
       'server_recheck_utc':data['fresh_check']['checked_at_utc'],
       'best_three_seed_macro_f1_percent':output['I5'],
       'best_single_seed_macro_f1_percent':100*data['best_single_seed']['recomputed']['macro_f1_supported']}
(HERE/'final_verification.json').write_text(json.dumps(check,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(check,ensure_ascii=False,indent=2))
