"""Paired fast-headless evaluation of simulator-trained policies against archived teacher episodes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import time
import numpy as np
from simulator_ppo import PARENT,RUN,WATCH_SEED,model_path,read_json
from experiment import save
from planning_env import OUT
from transfer_study import comparison
from strategy_experiment import game, working_player


def native_references():
    source=read_json(OUT/"seed-sweep-256.json")["runs"]
    by_seed={r["seed"]:r["score"] for r in source if r["seed"]!=WATCH_SEED}
    seeds=np.random.default_rng(783117).choice(sorted(by_seed),64,replace=False).tolist()
    return seeds,by_seed


def evaluate(block):
    seeds,teacher=native_references()
    path=RUN/f"native-{block}.json"
    summary=read_json(RUN/"learning.json")
    if block=="refinement":
        report=read_json(RUN/"counterfactual.json");stage=4
        new,old=report["test"]["stage-4"],report["test"]["stage-3"]
        if report["versus_parent"]["ci95"][0]<=0 or (new["below_goal"]>=old["below_goal"] and new["mean"]<=old["mean"]):
            print("Refinement did not satisfy the simulator evaluation")
            return
        # Separate fresh teacher seeds from a smaller overlap for direct comparison to stage 3.
        remaining=sorted(set(teacher)-set(seeds))
        fresh=np.random.default_rng(88937).choice(remaining,32,replace=False).tolist()
        plans=[(s,"stage-4") for s in fresh+seeds[:16]]
    elif block=="final":
        test=read_json(RUN/"holdout.json")
        stage=test["selected"]
        if test["stages"][str(stage)]["vs_parent"]["ci95"][0]<=0:
            print("No independently supported simulator improvement")
            return
        plans=[(s,f"stage-{stage}") for s in seeds]
    else:
        stage=int(block[-1])
        if summary["stages"][stage-1]["vs_parent"]["mean"]<=0:
            print("No positive development result in this stage")
            return
        plans=[(seed,name) for i,seed in enumerate(seeds[:16])
               for name in ([f"stage-{stage}"] if stage==2 else
               ([f"stage-{stage}","parent","teacher"] if i<8 else [f"stage-{stage}","parent"]))]
    nets={"parent":PARENT, "teacher":None, **{f"stage-{i}":model_path(i) for i in (1,2,3,4)}}
    worker=working_player()
    def identity(file):
        return "balanced-256" if file is None else sha256(file.read_bytes()).hexdigest()
    def key(row):return row["seed"],row["model"],row["identity"]
    already={}
    for previous in RUN.glob("native-*.json"):
        for row in read_json(previous)["runs"]:already[key(row)]=row
    wanted=[(seed,name,identity(nets[name])) for seed,name in plans]
    missing=[v for v in wanted if v not in already]
    start=time.perf_counter()
    def execute(job):
        seed,name,digest=job
        row=game(worker,seed,nets[name],settings={"SUSHI_LEAN":"1","SUSHI_FAST_START":"1"})
        return dict(row,model=name,identity=digest)
    result=dict(block=block,parallel=4,fast_start=True,lean=True,
                reference="seed-sweep-256.json",planned=len(wanted),runs=[])

    def record():
        result["runs"]=[already[k] for k in wanted if k in already]
        result["elapsed_this_invocation"]=time.perf_counter()-start
        save(path,result)

    with ThreadPoolExecutor(4) as pool:
        for i,row in enumerate(pool.map(execute,missing)):
            already[key(row)]=row
            record()
            if (i+1)%8==0:print(block,i+1,"/",len(missing),flush=True)
    record()
    for name in {v[1] for v in wanted}:
        rows=[already[k] for k in wanted if k[1]==name]
        result.setdefault("versus_archived_teacher",{})[name]=dict(
            paired=comparison([r["score"] for r in rows],[teacher[r["seed"]] for r in rows]),
            mean=np.mean([r["score"] for r in rows]),teacher_mean=np.mean([teacher[r["seed"]] for r in rows]))
    if block=="refinement":
        unseen=[r for r in result["runs"] if r["seed"] in fresh]
        result["fresh_vs_teacher"]=comparison([r["score"] for r in unseen],[teacher[r["seed"]] for r in unseen])
    for control in (("parent","teacher","stage-3") if block=="refinement" else ("parent","teacher")):
        pairs=[(already[k],already[(k[0],control,identity(nets[control]))]) for k in wanted if k[1]==f"stage-{stage}"
               and (k[0],control,identity(nets[control])) in already]
        if pairs:
            result.setdefault("versus_contemporary_controls",{})[control]=comparison(
                      [a["score"] for a,b in pairs],[b["score"] for a,b in pairs])
    save(path,result)
    print(block,result["versus_archived_teacher"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("block",choices=["stage1","stage2","final","refinement"])
    evaluate(p.parse_args().block)
