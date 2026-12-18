"""Recover citation metadata from the archived primary arXiv pages."""
import html,json,re
from pathlib import Path
base=Path(__file__).parent
catalog=json.loads((base/'literature_catalog_current.json').read_text(encoding='utf8'))
venues={'2307.05845':('CVPR',2024),'2309.16020':('NeurIPS',2023),
 '2404.18873':('CVPR',2024),'2405.14702':('NeurIPS',2024),
 '2406.18572':('ICML',2024),'2412.06781':('CVPR',2025),
 '2503.16423':('WACV',2026),'2505.13731':('NeurIPS',2025),
 '2510.01448':('CVPR',2026),'2602.12617':('CVPR',2026),
 '2604.16248':('CVPR EarthVision Workshop',2026)}
for paper in catalog:
 pid=paper['id'];raw=(base/'papers'/(pid+'_abs.html')).read_text(encoding='utf8')
 paper['authors']=[html.unescape(v) for v in re.findall(r'<meta name="citation_author" content="([^"]+)"',raw)]
 dates=re.findall(r'<meta name="citation_date" content="([^"]+)"',raw)
 paper['first_date']=dates[0] if dates else None
 version=re.search(r'arXiv:'+re.escape(pid)+r'(v\d+)',paper.get('full_text','')+' '+paper['metadata_text'])
 paper['version']=pid+version[1] if version else pid
 if pid in venues:paper['venue'],paper['publication_year']=venues[pid]
 else:paper['publication_year']=int('20'+pid[:2])
(base/'literature_catalog_current.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'papers':len(catalog),'with_authors':sum(bool(p['authors']) for p in catalog),
                  'versions':{p['id']:p['version'] for p in catalog if p['id'] in ('2606.08918','2505.13731')}}))
