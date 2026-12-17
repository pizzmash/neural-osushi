"""Summarize final frozen policies, preserving per-seed comparisons and the two native cohorts."""
from collections import Counter
from hashlib import sha256
import json
import numpy as np
from token_rollout import RUN
from token_report import native, read
from token_evaluation import paired
from train_tokens import write

def simulation(names):
    details={};scores={}; cohort=None
    for label in names:
        data=read(RUN/(label+".json"))
        this=(data["first_seed"],data["count"])
        if cohort is not None and cohort!=this: raise ValueError("Unequal seed cohorts")
        cohort=this
        for name,rec in data["arms"].items():
            score=np.array(rec["per_seed"])[:,0]
            if len(score)!=this[1] or name in scores: raise ValueError(name)
            scores[name]=score
            details[name]={k:v for k,v in rec.items() if k!="per_seed"}
            details[name].update(below6500=int((score<6500).sum()),worst_seed=int(this[0]+score.argmin()),
                best_seed=int(this[0]+score.argmax()),histogram=dict(sorted(Counter(map(int,score)).items())))
    return dict(first_seed=cohort[0],n=cohort[1],arms=details,
                comparisons={x+" vs "+y:paired(a,b) for x,a in scores.items() for y,b in scores.items() if x!=y})

def make():
    selection=read(RUN/"selection.json")
    outcome=dict(selection=selection,common_1536=simulation(["holdout-first","holdout-mlp","holdout-forecast",
                                                           "holdout-raw","holdout-raw-other"]))
    results=read(RUN/"native-controls.json")+read(RUN/"native-candidates.json")+read(RUN/"native-raw.json")
    candidate=RUN/"native-final24.json"
    if candidate.exists() and len(read(candidate))==24:results+=read(candidate)
    outcome["native24"]=native(results)
    records=read(RUN/"native-confirmation-control.json")+read(RUN/"native-confirmation-model.json")+read(RUN/"native-raw-final.json")
    add=RUN/"native-scale32.json"
    if add.exists() and len(read(add))==32:records+=read(add)
    outcome["native32"]=native(records)
    name=selection["transformer"]
    eligible=[r for r in results+records if r["model"] in ("stage-4",name)]
    if len(eligible)==112:outcome["native56"]=native(eligible)
    if (RUN/"final-scale.json").is_file():
        outcome["final2048"]=simulation(["final-reference","final-scale"])
    learns={}
    for f in sorted(RUN.glob("*/progress.json")):
        d=read(f);c=d["curve"]
        learns[f.parent.name]=dict(arch=d["arch"],forecast=d["forecast"],parameters=d["trainable"],
             batch_size=d["batch"],workers=d["workers"],ppo_episodes=d["ppo_episodes"],
             distill_episodes=sum(r["episodes"] for r in c if r["kind"]=="distill"),decisions=sum(r["decisions"] for r in c),
             training_seconds=d["training_seconds"],steps_per_second=sum(r["decisions"] for r in c)/d["training_seconds"],
             selected_update=d["selected_update"],selected_sha256=sha256((f.parent/"best.pt").read_bytes()).hexdigest())
    outcome["training"]=learns
    write(RUN/"strategy-outcome.json",outcome)
    return outcome

if __name__=="__main__":make()
