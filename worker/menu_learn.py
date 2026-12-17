"""Episodic cross-entropy policy search on scored rounds of the licensed engine."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import statistics
import time
import numpy as np
from cadence import play
from experiment import ROOT, save

OUT=ROOT/"results"
INITIAL=[5,1,1,1,.3,.2,.1,.2,1,2,.7]
SCALE=[.8,1,.65,.75,.55,.23,.15,.4,.9,1.3,.55]
CADENCE=35

def menu_settings(w,strict,stocks,reserve,schedule):
    conf=dict(SUSHI_POLICY="menu",SUSHI_MENU=",".join(map(str,w)),SUSHI_STRICT=str(int(strict)))
    conf["SUSHI_RESERVE_SLOTS"]=str(reserve)
    conf["SUSHI_STOCK_WEIGHTS"]=",".join(map(str,stocks))
    for name,value in (schedule or {}).items():
        if name not in ("rice_plan","last_raw","last_nori","avoid_nori","quick_return","refill_work","finish_window","forecast","batch_limit","slice_cost","stockout_prep","turnover","empty_slab"):
            raise ValueError(f"Unknown scheduling parameter {name}")
        conf["SUSHI_"+name.upper()]=str(int(value))
    return conf

def trial(worker,seed,w,strict=True,period=CADENCE,visible=False,paired=False,trace=False,stocks=(0,0,0,0),reserve=0,schedule=None,*,audio=False):
    conf=menu_settings(w,strict,stocks,reserve,schedule)
    result=play(worker,seed,period,visible,paired,trace,conf,audio=audio)
    logs=(ROOT/result["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
    entries=[x[13:].split("|") for x in logs if x.startswith("SUSHI served ")]
    if not entries and result["score"]:
        raise RuntimeError("Scored episode lacks serving events")
    dishes=Counter(int(x[3]) for x in entries)
    missed=sum(int(x[4])<=0 for x in entries)
    result.update(served=len(entries),incorrect=missed,fish_counts=dict(dishes),
                  strict=bool(strict),perfect_bonuses=(result["score"]-70*(len(entries)-missed)-10*missed)/100)
    return result


def test_set(worker,models,seeds,strict=True,period=CADENCE):
    jobs=[(weights,seed) for seed in seeds for weights in models]
    with ThreadPoolExecutor(4) as pool:
        runs=list(pool.map(lambda job:trial(worker,job[1],job[0],strict,period),jobs))
    return [[r for r in runs[i::len(models)]] for i in range(len(models))]


def train(worker,epochs):
    path=OUT/"menu-training.json"
    state=json.loads(path.read_text()) if path.exists() else dict(curve=[],mean=INITIAL,scale=SCALE,champion=INITIAL)
    for k in range(len(state["curve"]),epochs):
        start=time.perf_counter()
        center=np.array(state["mean"])
        scale=np.array(state["scale"])
        rng=np.random.default_rng(9470+k)
        models=[state["champion"],center.tolist()]+[list(center+scale*rng.normal(size=len(center))) for _ in range(6)]
        seeds=[4100+2*k,4101+2*k]
        batches=test_set(worker,models,seeds)
        # Penalize actual incorrect serves for selection, retaining the unmodified game score.
        utilities=[statistics.mean(r["score"]-200*r["incorrect"] for r in batch) for batch in batches]
        top=np.argsort(utilities)[::-1][:3]
        elites=np.array([models[i] for i in top])
        state["mean"]=(.22*center+.78*elites.mean(axis=0)).tolist()
        state["scale"]=np.maximum(np.array(SCALE)*.22,.35*scale+.65*elites.std(axis=0)).tolist()
        state["champion"]=models[top[0]]
        state["curve"].append(dict(seeds=seeds,models=models,utilities=utilities,runs=batches,
                                   champion=state["champion"],seconds=time.perf_counter()-start))
        save(path,state)
        print("generation",k+1,"best mean",max(utilities),flush=True)


def development(worker):
    state=json.loads((OUT/"menu-training.json").read_text())
    models=[INITIAL,state["mean"],state["champion"],state["curve"][len(state["curve"])//2-1]["champion"]]
    groups=test_set(worker,models,range(7200,7206))
    means=[statistics.mean(r["score"]-200*r["incorrect"] for r in runs) for runs in groups]
    index=means.index(max(means))
    save(OUT/"menu-model.json",dict(weights=models[index],period_ms=CADENCE,strict=True,variant=index,
                                   development_mean=means[index],objective="game score - 200 * incorrect serves"))
    save(OUT/"menu-development.json",dict(means=means,groups=groups))
    print("dev",means,flush=True)


def selected(worker,seed,visible=False,paired=False,trace=False):
    model=json.loads((OUT/"menu-model.json").read_text())
    return trial(worker,seed,model["weights"],model["strict"],model["period_ms"],visible,paired,trace)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","dev","evaluate","baseline","regression"])
    p.add_argument("worker",type=Path)
    p.add_argument("--epochs",type=int,default=5)
    p.add_argument("--seed",type=int,default=9100)
    p.add_argument("--count",type=int,default=16)
    a=p.parse_args()
    if a.mode=="train": train(a.worker,a.epochs)
    elif a.mode=="dev": development(a.worker)
    elif a.mode=="regression":
        from compare import compare
        with ThreadPoolExecutor(2) as pool:
            pair=list(pool.map(lambda visible:trial(a.worker,a.seed,INITIAL,True,CADENCE,visible,True,True),(False,True)))
        report=compare(*(ROOT/r["path"]/"trace.csv" for r in pair))
        save(OUT/"menu-paired.json",dict(runs=pair,comparison=report))
        print([r["score"] for r in pair],report["differences"],flush=True)
    elif a.mode=="baseline":
        with ThreadPoolExecutor(4) as pool:
            runs=list(pool.map(lambda seed:trial(a.worker,seed,INITIAL,False),range(a.seed,a.seed+a.count)))
        save(OUT/"menu-baseline.json",runs)
    else:
        with ThreadPoolExecutor(4) as pool:
            runs=list(pool.map(lambda seed:selected(a.worker,seed),range(a.seed,a.seed+a.count)))
        save(OUT/"menu-held-out.json",runs)
        print([r["score"] for r in runs],flush=True)
