"""Online data collection and fitted Q iteration for joint ingredient/customer choices."""
import argparse
import gzip
import json
from pathlib import Path
import statistics
import numpy as np
from experiment import ROOT, batch, save
from refine import observations

OUT=ROOT/"results"
CHECKPOINT=OUT/"joint-training.json"
# Same greedy preference as joint_rule, expressed in the shared feature space.
PRIOR=np.array([3.,0.,.6,-.3,0.,.3])
DIMS=len(PRIOR)

def numeric(r):
    log=(ROOT/r["path"]/"player.log").read_text(encoding="utf-8",errors="replace")
    return dict(seed=r["seed"],score=r["score"],choices=[s[13:] for s in log.splitlines() if s.startswith("SUSHI choice ")])

def fit(data):
    x,rewards,next_rows,discount=map(np.asarray,zip(*[t for ep in data for t in observations(ep)]))
    q=np.zeros(DIMS+1)
    regularizer=np.eye(len(q))*2.
    for _ in range(25):
        y=rewards+discount*np.max(next_rows@q,axis=1)
        q=np.linalg.solve(x.T@x+regularizer,x.T@y)
    return q[1:]

def train(worker,epochs):
    state=json.loads(CHECKPOINT.read_text()) if CHECKPOINT.exists() else dict(curve=[],weights=PRIOR.tolist())
    data=[]
    for record in state["curve"]:
        with gzip.open(OUT/record["data"],"rt",encoding="utf-8") as f:
            data.extend(json.loads(line) for line in f)
    for k in range(len(state["curve"]),epochs):
        # Exploratory softmax around the current estimates, mixed with a uniform trajectory.
        jobs=[(2000+4*k+i,"joint_learned",([0.]*DIMS if i==0 else state["weights"]),True,False) for i in range(4)]
        runs,seconds=batch(worker,jobs,4)
        new=[numeric(r) for r in runs]
        data.extend(new)
        q=fit(data)
        weights=(PRIOR*.5+q*3.).tolist()
        fname=f"joint-choices-{k:02d}.jsonl.gz"
        with gzip.open(OUT/fname,"wt",encoding="utf-8") as out:
            for ep in new: out.write(json.dumps(ep)+"\n")
        state.update(weights=weights,q=q.tolist(),ridge=2.,iterations=25,gamma_per_7s=.90)
        state["curve"].append(dict(epoch=k+1,seconds=seconds,runs=runs,decisions=sum(len(ep["choices"]) for ep in new),
                                   data=fname,weights=weights))
        save(CHECKPOINT,state)
        print(k+1,statistics.mean(r["score"] for r in runs),flush=True)

def dev(worker):
    state=json.loads(CHECKPOINT.read_text())
    q=np.array(state["q"])
    choices={"fitted":q.tolist(),"regularized":state["weights"],"prior_plus_value":(PRIOR+q).tolist()}
    jobs=[(6500+i,"joint_learned",w,False,False) for i in range(8) for w in choices.values()]
    runs,sec=batch(worker,jobs,4)
    scores={n:[r["score"] for r in runs[j::len(choices)]] for j,n in enumerate(choices)}
    winner=max(scores,key=lambda n:sum(scores[n]))
    model=dict(policy="joint_learned",variant=winner,weights=choices[winner],period_ms=600,fish_options=[0,1,2])
    save(OUT/"joint-development.json",dict(seconds=sec,scores=scores,runs=runs,selected=winner))
    save(OUT/"joint-model.json",model)
    print(scores,winner,flush=True)

def evaluate(worker):
    model=json.loads((OUT/"joint-model.json").read_text())
    kinds=["joint_random","joint_rule","joint_learned"]
    jobs=[(8500+i,k,model["weights"],False,False) for i in range(16) for k in kinds]
    runs,sec=batch(worker,jobs,4)
    scores={n:[r["score"] for r in runs[j::len(kinds)]] for j,n in enumerate(kinds)}
    save(OUT/"joint-held-out.json",dict(seconds=sec,scores=scores,runs=runs))
    print({n:statistics.mean(s) for n,s in scores.items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","dev","evaluate"])
    p.add_argument("worker",type=Path)
    p.add_argument("--epochs",type=int,default=6)
    a=p.parse_args()
    if a.mode=="train": train(a.worker,a.epochs)
    elif a.mode=="dev": dev(a.worker)
    else: evaluate(a.worker)
