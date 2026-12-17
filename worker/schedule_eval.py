"""Paired score-attack trials for refill scheduling, using stock and orders visible now."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import random
from experiment import ROOT, save
from inventory import CASES as INVENTORY_CASES, play_model

OUT = ROOT / "results"
# The menu weights and the cadence are shared by every variant.
NAV = dict(quick_return=1)
READY = dict(quick_return=1, avoid_nori=1)
BASIC = dict(READY, rice_plan=2)
CASES = {
    "previous": {},
    "return": NAV,
    "available": READY,
    "one": dict(READY, rice_plan=1),
    "rice": BASIC,
    "last_raw": dict(BASIC, last_raw=2),
    "last_nori": dict(BASIC, last_nori=2),
    "both": dict(BASIC, last_raw=2, last_nori=2),
    "one_both": dict(READY, rice_plan=1, last_raw=2, last_nori=2),
}
METRICS = ("score","incorrect","served","make_without_rice_s","fillets_added_during_refill",
           "nori_wait_s","cuts_outside_refill","other_serves_during_nori","tray_shortcuts","interior_shortcuts")

def model(name):
    weights=json.loads((OUT/"menu-training.json").read_text())["curve"][1]["champion"]
    selected=json.loads((OUT/"inventory-development.json").read_text())["selection"]
    period,stocks=next((p,s) for n,p,s in INVENTORY_CASES if n==selected)
    return dict(weights=weights,period_ms=period,stocks=stocks,reserve_slots=2,parent_generation=2,
                training="cross-entropy",strict=True,schedule=CASES[name],variant=name)

def evaluate(worker,names,seeds,visible=False):
    def run(job):
        seed,name=job
        return play_model(worker,seed,model(name),visible=visible,trace=visible)
    jobs=[(seed,name) for seed in seeds for name in names]
    with ThreadPoolExecutor(1 if visible else 4) as pool:
        runs=list(pool.map(run,jobs))
    stats={}
    for name in names:
        group=[r for r in runs if r["variant"]==name]
        stats[name]={k:statistics.mean(r[k] for r in group) for k in METRICS}
        stats[name]["ebi_overlap"]=statistics.mean(r["other_serves_during_raw"][5] for r in group)
    return dict(seeds=list(seeds),means=stats,runs=runs)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["dev","test","visible","last-unit","promote","random"])
    p.add_argument("worker",type=Path)
    p.add_argument("--visible-policy",choices=["previous","selected"])
    args=p.parse_args()
    if args.mode=="random":
        winner=json.loads((OUT/"scheduling-dev.json").read_text())["selected"]
        sample_seed=1240137019
        seeds=random.Random(sample_seed).sample(range(20000000,90000000),24)
        result=evaluate(args.worker,list(dict.fromkeys(["previous",winner])),seeds)
        result.update(sample_seed=sample_seed,selected=winner)
        save(OUT/"scheduling-random.json",result)
        print({n:round(v["score"],1) for n,v in result["means"].items()})
        raise SystemExit(0)
    if args.mode=="last-unit":
        result=evaluate(args.worker,["rice","last_raw","last_nori","both"],range(13700,13708))
        save(OUT/"scheduling-last-unit.json",result)
        raise SystemExit(0)
    if args.mode=="promote":
        test=json.loads((OUT/"scheduling-test.json").read_text())
        name=test["selected"]
        if name=="previous": raise SystemExit("Reference policy won selection.")
        displayed=[json.loads((OUT/f"scheduling-visible-{k}.json").read_text()) for k in ("previous","selected")]
        if displayed[0]["seeds"]!=displayed[1]["seeds"]: raise ValueError("Unpaired visible comparison")
        scores=[test["means"],dict(displayed[0]["means"],**displayed[1]["means"])]
        if any(row[name]["score"]<=row["previous"]["score"] or row[name]["incorrect"]>0 for row in scores):
            raise SystemExit("Candidate did not improve both comparisons with zero wrong serves.")
        save(OUT/"production-model.json",model(name))
        print(name)
        raise SystemExit(0)
    if args.mode=="visible" and args.visible_policy:
        name="previous" if args.visible_policy=="previous" else json.loads((OUT/"scheduling-dev.json").read_text())["selected"]
        result=evaluate(args.worker,[name],[13600,13601],True)
        save(OUT/f"scheduling-visible-{args.visible_policy}.json",result)
        print(name,[r["score"] for r in result["runs"]],flush=True)
        raise SystemExit(0)
    if args.mode=="dev":
        result=evaluate(args.worker,list(CASES),range(12400,12406))
        # Require zero incorrect serves when selecting a candidate.
        eligible=[k for k in CASES if result["means"][k]["incorrect"]==0]
        result["selected"]=max(eligible,key=lambda n:result["means"][n]["score"])
    else:
        winner=json.loads((OUT/"scheduling-dev.json").read_text())["selected"]
        if args.mode=="test":
            result=evaluate(args.worker,list(dict.fromkeys(["previous",winner])),range(13600,13616))
        else:
            result=evaluate(args.worker,list(dict.fromkeys(["previous",winner])),[13600,13601],True)
        result["selected"]=winner
    save(OUT/f"scheduling-{args.mode}.json",result)
    print(result["selected"],{n:round(v["score"],1) for n,v in result["means"].items()},flush=True)
