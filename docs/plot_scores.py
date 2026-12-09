"""Regenerate the README distribution graphic from the paired audit."""
import json
from pathlib import Path

folder = Path(__file__).resolve().parent
rows = json.loads((folder.parent/'results/expanded-strategy/oracle/test/audit.json').read_text())
canvas = ['<svg xmlns="http://www.w3.org/2000/svg" width="960" height="358" viewBox="0 0 960 358" role="img" aria-labelledby="title">',
          '<title id="title">Score distribution for 384 paired episodes</title>',
          '<rect width="960" height="358" rx="16" fill="#f5f8f7"/>',
          '<g font-family="system-ui,sans-serif" fill="#163336">']


def label(x, y, text, size=14, weight=500, anchor='middle'):
    canvas.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}">{text}</text>')


label(32,41,'Score distribution',24,700,'start')
label(32,66,'384 paired episodes  /  100-point bins',14,400,'start')
colors = ['#697e99','#008369']
for j, series in enumerate(['expanded-phase4','Oracle  × 2']):
    x = 586+j*194
    canvas.append(f'<rect x="{x}" y="33" width="14" height="14" rx="3" fill="{colors[j]}"/>')
    label(x+22,46,series,15,600,'start')
for n in (0,50,100,150,200):
    y = 301-.83*n
    canvas.append(f'<path d="M63 {y} H935" stroke="#d4dddf" stroke-width="1"/>')
    label(50,y+4,n,12,400,'end')
for i,lo in enumerate(range(7200,8300,100)):
    center = 103+i*79
    label(center,326,f'{lo:,}',13)
    for j,key in enumerate(('base','refined')):
        n = sum(lo<=r[key]['score']<lo+100 for r in rows)
        if not n: continue
        x, h = center-26+j*28,max(2,n*.83)
        canvas.append(f'<rect x="{x}" y="{301-h}" width="24" height="{h}" rx="2" fill="{colors[j]}"/>')
        label(x+12,294-h,n,12,600)
canvas.append('</g></svg>')
(folder/'scores.svg').write_text('\n'.join(canvas)+'\n')
