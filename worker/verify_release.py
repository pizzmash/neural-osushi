"""Test a full-tray regression, then evaluate the frozen controller on fresh orders."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse,json,statistics
from inventory import ROOT,OUT,selected,play_model
from experiment import save

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    a=p.parse_args()
    with ThreadPoolExecutor(4) as pool:
        regress=list(pool.map(lambda s:selected(a.worker,s,trace=True),(9300,9400)))
        save(OUT/"full-tray-regression.json",regress)
        print("retest",[r["score"] for r in regress],flush=True)
        if min(r["score"] for r in regress)<5500:
            raise RuntimeError("Full-tray regression remains")
        model=json.loads((OUT/"production-model.json").read_text())
        control=dict(model,stocks=[0,0,0,0],variant="matched_no_prep")
        jobs=[(seed,variant) for seed in range(9500,9516) for variant in (model,control)]
        runs=list(pool.map(lambda job:play_model(a.worker,*job,trace=(job[0]<9503 and job[1] is model)),jobs))
        save(OUT/"release-held-out.json",dict(seeds=list(range(9500,9516)),policy=runs[::2],control=runs[1::2]))
        print("held out",[r["score"] for r in runs[::2]],flush=True)
