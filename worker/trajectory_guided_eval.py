"""Verify the locked ordinary-decision student on fresh paired games."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT/'results/trajectory-guided-student'
BENCHMARK = ROOT/'results/preserved-trim/fallback.pt'


def run(mode):
    from search_report import pair, stats
    study=json.loads((OUT/'ordinary/result.json').read_text())
    checkpoint=OUT/'ordinary/best.pt'
    assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()==study['selected_sha256']
    assert hashlib.sha256(BENCHMARK.read_bytes()).hexdigest()==study['teacher']
    n,first=(8192,75600000) if mode=='sim' else (32,75700000)
    start=time.monotonic()
    if mode=='sim':
        import torch
        from fresh_trim_train import Pool,saved,evaluate
        torch.set_num_threads(1)
        paths=dict(student=checkpoint,trajectory=BENCHMARK,source=ROOT/'results/averaged-mc/best.pt')
        assert hashlib.sha256(paths['source'].read_bytes()).hexdigest()==study['source']
        pool=Pool(128,4,trim_decisions=True,preserve_parent=True)
        try:
            runs={}
            for key,path in paths.items():
                net=saved(path)
                runs[key]=evaluate(net,pool,first,n)
                print(key,stats(runs[key])['mean'],flush=True)
        finally:
            pool.close()
    else:
        names={'student':'../trajectory-guided-student/ordinary/best.pt','trajectory':'../preserved-trim/fallback.pt'}
        subprocess.run([sys.executable,'-u',str(ROOT/'worker/token_native.py'),'evaluate',*names.values(),
                        '--count',str(n),'--seed',str(first),'--charge-latency','--resume',
                        '--output','../trajectory-guided-student/native-ordinary'],check=True,cwd=ROOT)
        rows=json.loads((OUT/'native-ordinary.json').read_text())
        runs={k:sorted((r for r in rows if r['model']==v),key=lambda r:r['seed']) for k,v in names.items()}
        assert all(r['charged'] for v in runs.values() for r in v)
    assert all([r['seed'] for r in group]==list(range(first,first+n)) for group in runs.values())
    report=dict(first=first,n=n,candidate=study['selected_sha256'],seconds=time.monotonic()-start,
                models={k:dict(**stats(v),wrong=sum(r['wrong' if mode=='sim' else 'incorrect'] for r in v))
                        for k,v in runs.items()},
                paired={k:pair(runs['student'],v) for k,v in runs.items() if k!='student'},
                scores={k:[int(r['score']) for r in v] for k,v in runs.items()})
    path=OUT/f'confirmation-{mode}.json'
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(report,indent=2)+'\n')
    tmp.replace(path)
    print(report['paired'],flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('sim','native'))
    run(cli.parse_args().mode)
