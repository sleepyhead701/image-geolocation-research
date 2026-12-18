import argparse,json,re
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('ids',nargs='+');a=p.parse_args()
for pid in a.ids:
 d=json.loads((Path(__file__).parent/'papers'/(pid+'.json')).read_text(encoding='utf8'))
 text=d.get('full_text') or d['metadata_text']
 start=text.find('arXiv:')
 text=text[start:] if start>=0 else text
 abstract=text.find('Abstract')
 intro=text.find('1 Introduction',abstract)
 print('\n###',pid,d['title'])
 print(text[abstract:intro] if intro>abstract and intro-abstract<7000 else text[abstract:abstract+1800])
 matches=list(re.finditer(r'\n\s*(?:3(?:\.\d)?\s+(?:Method|Approach|GLOBE)|4\s+(?:Method|Model)|III\s+(?:Method|Proposed)|Method\s*\n)',text,re.I))
 if matches:
  m=matches[0];print('\nMETHOD:',text[m.start():m.start()+2800])
