"""Validate the locked simulator winner with the ranking-disabled research player."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from search_report import pair, stats

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'results/fresh-trim'


def main():
    spec=json.loads((RUN/'protocol.json').read_text())
    result=json.loads((RUN/'result.json').read_text())
    if not result['simulator_improvement']:
        raise ValueError('Independent simulator comparison did not qualify for player evaluation')
    selected=result['checkpoint']['sha256']
    ref=ROOT/'results/preserved-trim/fallback.pt'
    for path,expected in [(RUN/'best.pt',selected),(ref,spec['reference']['sha256'])]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
    plan=spec['evaluation']['native']
    models={'trajectory':'../preserved-trim/fallback.pt','fresh':'../fresh-trim/best.pt'}
    start=time.monotonic()
    subprocess.run([sys.executable,'-u',str(ROOT/'worker/token_native.py'),'evaluate',*models.values(),
                   '--count',str(plan['count']),'--seed',str(plan['first']),'--charge-latency','--resume',
                   '--output','../fresh-trim/native'],check=True,cwd=ROOT)
    data=json.loads((RUN/'native.json').read_text())
    groups={key:sorted((r for r in data if r['model']==path),key=lambda r:r['seed']) for key,path in models.items()}
    for rows in groups.values():
        assert [r['seed'] for r in rows]==list(range(plan['first'],plan['first']+plan['count']))
        assert all(r['charged'] for r in rows)
    report=dict(checkpoint=selected,seed=plan['first'],n=plan['count'],seconds=time.monotonic()-start,
                models={k:dict(**stats(rows),wrong=sum(r['incorrect'] for r in rows),
                    fresh_returns=sum(r.get('fresh_return',0) for r in rows)) for k,rows in groups.items()},
                paired=pair(groups['fresh'],groups['trajectory']))
    (RUN/'native-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
    print(report['paired'],flush=True)


if __name__=='__main__':
    main()
