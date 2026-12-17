"""Measure points at different input cadences with the same seeded orders and policy."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
from statistics import mean
from uuid import uuid4
from experiment import ROOT, save
from trial import run


def play(worker, seed, period, visible=False, paired=False, trace=False, conf=None, *, audio=False):
    out = ROOT/"captures"/"cadence"/uuid4().hex
    settings = dict(SUSHI_EXPLORE="0", SUSHI_PERIOD_MS=str(period))
    # The menu controller selects both fish and plate. It never calls ChoosePlate.
    if (conf or {}).get("SUSHI_POLICY") != "menu":
        model = json.loads((ROOT/"results/joint-model.json").read_text())
        settings.update(SUSHI_POLICY=model["policy"], SUSHI_WEIGHTS=",".join(map(str, model["weights"])))
    settings.update(conf or {})
    result = run(worker,out,seed,0,visible,trace,paired,settings,audio=audio)
    result.update(period_ms=period,path=str(out.relative_to(ROOT)),policy=settings["SUSHI_POLICY"])
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--periods",nargs="+",type=int,default=[65,125,250,600])
    p.add_argument("--seed",type=int,default=6900)
    p.add_argument("--count",type=int,default=3)
    p.add_argument("--parallel",type=int,default=2)
    p.add_argument("--visible",action="store_true")
    p.add_argument("--paired",action="store_true")
    p.add_argument("--trace",action="store_true")
    a=p.parse_args()
    jobs=[(a.seed+i,p) for i in range(a.count) for p in a.periods]
    with ThreadPoolExecutor(1 if a.visible else a.parallel) as pool:
        runs=list(pool.map(lambda job:play(a.worker,*job,a.visible,a.paired,a.trace),jobs))
    scores={p:[r["score"] for r in runs if r["period_ms"]==p] for p in a.periods}
    save(a.out,dict(scores=scores,means={p:mean(v) for p,v in scores.items()},runs=runs))
    print(scores,flush=True)
