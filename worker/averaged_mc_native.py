"""Compare a promising direct student with both baselines in the local headless player."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time
from search_report import pair, stats


ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/averaged-mc'
FIRST=73600000
N=32


def main():
    report=json.loads((RUN/'result.json').read_text())
    paired=report['paired']
    if paired['averaged']['ci'][0]<=0 or paired['trajectory']['ci'][1]<=0:
        print('Simulator comparison did not qualify for the headless trial.')
        return
    protocol=json.loads((RUN/'protocol.json').read_text())
    models={'distilled':('../averaged-mc/best.pt',report['sha256']),
            'averaged':('../fresh-trim/best.pt',protocol['parent']),
            'trajectory':('../preserved-trim/fallback.pt',protocol['trajectory'])}
    for name,expected in models.values():
        path=ROOT/'results/token-policy-v1'/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(path)
    start=time.monotonic()
    subprocess.run([sys.executable,'-u',str(ROOT/'worker/token_native.py'),'evaluate',
                    *(name for name,_ in models.values()),'--count',str(N),'--seed',str(FIRST),
                    '--charge-latency','--resume','--output','../averaged-mc/native'],check=True,cwd=ROOT)
    rows=json.loads((RUN/'native.json').read_text())
    groups={}
    for label,(name,_) in models.items():
        group=sorted((r for r in rows if r['model']==name),key=lambda r:r['seed'])
        assert [r['seed'] for r in group]==list(range(FIRST,FIRST+N)) and all(r['charged'] for r in group)
        groups[label]=group
    result=dict(first=FIRST,n=N,sha256=report['sha256'],seconds=time.monotonic()-start,
                models={k:dict(**stats(v),wrong=sum(r['incorrect'] for r in v)) for k,v in groups.items()},
                paired={k:pair(groups['distilled'],groups[k]) for k in ('averaged','trajectory')})
    (RUN/'native-comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['paired'],flush=True)


if __name__=='__main__':
    main()
