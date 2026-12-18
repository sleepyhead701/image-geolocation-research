"""Preserve current primary paper text; old catalog is a search seed only."""
import html
import json
import re
import time
from pathlib import Path
import requests

BASE=Path(__file__).resolve().parent
OUT=BASE/'papers';OUT.mkdir(exist_ok=True)
CORE={'2302.00275','2307.05845','2309.16020','2403.19584','2404.18873',
      '2405.14702','2406.07227','2406.18572','2412.06781','2503.16423',
      '2505.13731','2505.18700','2506.01277','2506.14674','2507.10473',
      '2509.01910','2510.01448','2511.01082','2601.23064','2602.09463',
      '2602.12617','2603.24376','2604.16248','2604.25390','2604.25533',
      '2605.00912','2606.04133','2606.08918','2608.21761'}

def strip(text):
    text=re.sub(r'<(script|style)\b[^>]*>.*?</\1>', '',text,flags=re.S)
    return html.unescape(re.sub('<[^>]+>',' ',text))

if __name__=='__main__':
    result=[]
    for path in sorted((BASE.parents[0]/'literature_2026/metadata').glob('*.json')):
        old=json.loads(path.read_text(encoding='utf8'));pid=path.stem
        destination=OUT/(pid+'.json')
        if destination.exists():
            result.append(json.loads(destination.read_text()));continue
        try:
            r=requests.get('https://arxiv.org/abs/'+pid,timeout=75);r.raise_for_status()
            raw=r.text
            title=re.search(r'<meta name="citation_title" content="([^"]+)"',raw)
            row={'id':pid,'url':'https://arxiv.org/abs/'+pid,
                 'title':html.unescape(title[1]) if title else old['title'],
                 'metadata_text':re.sub(r'\s+',' ',strip(raw)),
                 'checked_on':'2026-11-21','old_title':old.get('title')}
            (OUT/(pid+'_abs.html')).write_text(raw,encoding='utf8')
            if pid in CORE:
                time.sleep(3.1)
                r=requests.get('https://arxiv.org/html/'+pid,timeout=75)
                row['full_html_status']=r.status_code
                if r.ok:
                    (OUT/(pid+'_full.html')).write_text(r.text,encoding='utf8')
                    text=strip(r.text)
                    row['full_text']=re.sub(r'[ \t]+',' ',text)
            destination.write_text(json.dumps(row,ensure_ascii=False,indent=2),encoding='utf8')
            result.append(row)
            print(json.dumps({'id':pid,'title':row['title'],'full_html':row.get('full_html_status')}),flush=True)
        except Exception as e:
            print(json.dumps({'id':pid,'error':type(e).__name__}),flush=True)
        time.sleep(3.1)
    (BASE/'literature_catalog_current.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
