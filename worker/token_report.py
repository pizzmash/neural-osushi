"""Summarize seed-paired evidence for policy and feature selection."""
from collections import Counter
import json
from token_rollout import BASE,RUN
from token_evaluation import paired
from train_tokens import write
import numpy as np

def read(file):
    return json.loads(file.read_text())

def native(rows):
    models={}
    for row in rows:
        table=models.setdefault(row["model"],{})
        if row["seed"] in table: raise RuntimeError("Repeated native seed in one arm")
        table[row["seed"]]=row
    seeds=sorted(next(iter(models.values())))
    if not all(sorted(group)==seeds for group in models.values()):
        raise ValueError("Native score cohorts do not match")
    arms={}
    sc={}
    for key,data in models.items():
        a=np.array([data[s]["score"] for s in seeds])
        sc[key]=a
        arms[key]=dict(n=len(a),mean=float(a.mean()),minimum=int(a.min()),maximum=int(a.max()),
            p01=float(np.quantile(a,.01)),p05=float(np.quantile(a,.05)),median=float(np.median(a)),
            wrong=sum(v["incorrect"] for v in data.values()),wait_s=float(np.mean([v["wait_s"] for v in data.values()])),
            long_wait_pct=100*np.mean([bool(v["long_waits"]) for v in data.values()]),
            histogram={int(k):int(n) for k,n in sorted(Counter(a.tolist()).items())})
    return dict(seeds=seeds,arms=arms,comparisons={x+" vs "+y:paired(a,b) for x,a in sc.items() for y,b in sc.items() if x!=y})

def main():
    result={}
    arms={};scores={}
    for name in ("first","mlp","forecast"):
        data=read(RUN/("holdout-"+name+".json"))
        if data["count"]!=1536 or data["first_seed"]!=1930000:raise ValueError("Unexpected evaluation cohort")
        for k,record in data["arms"].items():
            a=np.array(record["per_seed"])[:,0]
            scores[k]=a
            arms[k]={k:v for k,v in record.items() if k!="per_seed"}
            arms[k]["histogram"]={int(k):int(v) for k,v in sorted(Counter(a.tolist()).items())}
    result["simulator"]=dict(n=1536,first_seed=1930000,arms=arms,comparisons=
        {x+" vs "+y:paired(a,b) for x,a in scores.items() for y,b in scores.items() if x!=y})
    result["native"]=native(read(RUN/"native-controls.json")+read(RUN/"native-candidates.json"))
    historical=read(RUN.parent/"strategy-input-test.json")
    def history(n):
        return [r["score"] for r in sorted(historical["runs"],key=lambda x:x["seed"]) if r["model"]==n]
    result["historical_forecast"]={k:paired(history(k),history(v)) for k,v in (("order","basic"),("both","stock"))}
    best={}
    for name in ("mlp-without-long","transformer-without-long","transformer-with-long"):
        ck=read(RUN/name/"branch.json")
        score=next(r["mean"] for r in ck["curve"] if r["epoch"]==ck["selected"])
        kind=name.split("-")[0]
        if kind not in best or score>best[kind][0]:best[kind]=(score,name+"/refined.pt")
    selection={k:v[1] for k,v in best.items()}
    if (RUN/"continuation-selection.json").exists():
        extra=read(RUN/"continuation-selection.json")
        selection["transformer"]=extra["selected"]
        result["continuation"]=extra
    if (RUN/"raw-selection.json").exists():
        raw=read(RUN/"raw-selection.json")
        result["raw_selection"]=raw
        selection=raw["choices"]
    write(RUN/"selection.json",selection)
    if (RUN/"native-confirmation-model.json").exists() and (RUN/"native-confirmation-control.json").exists():
        rows=read(RUN/"native-confirmation-model.json")+read(RUN/"native-confirmation-control.json")
        if len(rows)==64: result["confirmation"]=native(rows)
    if (RUN/"native-raw.json").exists() and len(read(RUN/"native-raw.json"))==24:
        result["native_raw_10k"]=native(read(RUN/"native-controls.json")+read(RUN/"native-raw.json"))
    if (RUN/"native-raw-final.json").exists() and len(read(RUN/"native-raw-final.json"))==32:
        result["native_raw_final"]=native(read(RUN/"native-confirmation-control.json")+read(RUN/"native-raw-final.json") + read(RUN/"native-confirmation-model.json"))
    write(RUN/"comparison.json",result)
    print(selection,flush=True)

if __name__=="__main__":main()
