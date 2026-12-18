"""Read the supplied workbook without changing Excel or evaluating external links."""
import hashlib
import json
from pathlib import Path
import posixpath
import xml.etree.ElementTree as ET
from zipfile import ZipFile

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'outputs/tong_hop_ket_qua_20261117/Tong_hop_tat_ca_ket_qua_20261117.xlsx'
OUT=Path(__file__).resolve().parent
NS={'s':'http://schemas.openxmlformats.org/spreadsheetml/2006/main',
    'r':'http://schemas.openxmlformats.org/officeDocument/2006/relationships'}

with ZipFile(SOURCE) as z:
    strings=[]
    if 'xl/sharedStrings.xml' in z.namelist():
        strings=[''.join(si.itertext()) for si in ET.fromstring(z.read('xl/sharedStrings.xml'))]
    rels={r.attrib['Id']:r.attrib['Target'] for r in ET.fromstring(z.read('xl/_rels/workbook.xml.rels'))}
    sheets=[]
    for sheet in ET.fromstring(z.read('xl/workbook.xml')).find('s:sheets',NS):
        target=rels[sheet.attrib['{'+NS['r']+'}id']]
        target=target.lstrip('/') if target.startswith('/') else posixpath.normpath('xl/'+target)
        cells=[];rows=[]
        for row in ET.fromstring(z.read(target)).findall('s:sheetData/s:row',NS):
            values=[]
            for cell in row:
                t=cell.attrib.get('t');v=cell.find('s:v',NS);f=cell.find('s:f',NS)
                raw=v.text if v is not None else None
                if t=='s':value=strings[int(raw)] if raw is not None else None
                elif t=='inlineStr':value=''.join(cell.find('s:is',NS).itertext())
                elif raw is None:value=None
                elif t in ('str','e'):value=raw
                elif t=='b':value=raw=='1'
                else:
                    try:value=float(raw);value=int(value) if value.is_integer() else value
                    except ValueError:value=raw
                record={'cell':cell.attrib['r'],'value':value}
                if f is not None:record['formula']=f.text
                cells.append(record);values.append(record)
            if any(c['value'] is not None for c in values):rows.append(values)
        sheets.append({'name':sheet.attrib['name'],'rows':rows,'cells':cells})
report={'source':str(SOURCE),'sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'formula_policy':'Cached workbook values read only; independently validate scientific metrics against run artifacts',
        'sheets':sheets}
(OUT/'workbook_extracted.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
for sheet in sheets:
    print(json.dumps({'sheet':sheet['name'],'nonempty_rows':len(sheet['rows']),
                      'first_rows':sheet['rows'][:8]},ensure_ascii=True))
