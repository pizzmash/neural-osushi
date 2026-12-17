"""A small simulation-only policy search. Native scores never enter candidate selection."""
import argparse
from pathlib import Path
import tempfile
import numpy as np
from planning_env import OUT, PlanningEnv, batch_play
from planning_eval import write


def scores(network, seeds, factory=PlanningEnv):
    result = []
    for i in range(0, len(seeds), 8):
        envs = [factory() for _ in seeds[i:i+8]]
        for env, seed in zip(envs,seeds[i:i+8]):
            env.reset(seed)
        batch_play(envs, network)
        result.extend(e.points for e in envs)
    return np.array(result)


def fit(factory):
    rng = np.random.default_rng(72150)
    base = np.loadtxt(OUT/"strategy-generation-1.csv",delimiter=",")
    candidates = [base]
    for scale in (.10,.20,.40):
        for _ in range(2):
            direction = rng.normal(0,scale,base.shape[1])
            for sign in (-1,1):
                n = base.copy()
                n[-1] += sign * direction
                candidates.append(n)
    train = list(range(50100,50116))
    valid = list(range(50300,50348))
    train_scores = [scores(n,train,factory).tolist() for n in candidates]
    shortlist = [0]+sorted(range(1,len(candidates)),key=lambda i:-np.mean(train_scores[i]))[:3]
    val = {i:scores(candidates[i],valid,factory).tolist() for i in shortlist}
    best = max(shortlist,key=lambda i:np.mean(val[i]))
    with (OUT/"transfer-candidate.csv").open("w",encoding="ascii",newline="\n") as output:
        np.savetxt(output,candidates[best],fmt="%.12g",delimiter=",")
    write("transfer-selection.json",dict(train_seeds=train,validation_seeds=valid,
          training=train_scores,validation=val,selected=best,base=0))
    print("selected",best,"validation mean difference",np.mean(val[best])-np.mean(val[0]),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--native",action="store_true")
    if p.parse_args().native:
        from transfer_capture import MODELS, SEEDS, run_group, working_player
        MODELS["candidate"]=OUT/"transfer-candidate.csv"
        run_group(working_player(),"transfer-candidate",[(s,"candidate",0,0) for s in SEEDS], workers=2, fast=False)
    else:
        from planning_frame_study import revision_factory
        with tempfile.TemporaryDirectory() as folder:
            fit(revision_factory("3956470",Path(folder)))
