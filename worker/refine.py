"""Fit an alternative action-value function from the original training episodes."""
import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from experiment import ROOT, MODEL, batch, save


def observations(episode):
    choices = []
    for line in episode["choices"]:
        t,score,a,raw = line.split("|")
        rows = np.array([[1.] + list(map(float,row.split(","))) for row in raw.split(";")])
        choices.append((float(t),int(score),int(a),rows))
    for i,(t,score,a,rows) in enumerate(choices):
        terminal = i+1 == len(choices)
        nt, ns, _, nr = (0.,episode["score"],0,rows) if terminal else choices[i+1]
        yield rows[a], (ns-score-3.*(t-nt))/100., nr, 0. if terminal else 0.90**((t-nt)/7.)


def fit():
    with gzip.open(ROOT/"results"/"training-choices.jsonl.gz","rt",encoding="utf-8") as saved:
        data = [sample for line in saved for sample in observations(json.loads(line))]
    x,r,next_x,discount = map(np.asarray,zip(*data))
    q = np.zeros(x.shape[1])
    diagnostics = []
    for _ in range(25):
        y = r + discount * np.max(next_x @ q,axis=1)
        q = np.linalg.solve(x.T@x + np.eye(x.shape[1])*2., x.T@y)
        diagnostics.append(float(np.sqrt(np.mean((x@q-y)**2))))
    result = dict(weights=q[1:].tolist(), intercept=float(q[0]), transitions=len(data),
                  iterations=25, ridge=2., bellman_rmse=diagnostics)
    save(ROOT/"results"/"fitted-q.json",result)


def dev(worker):
    pg = json.loads(MODEL.read_text(encoding="utf-8"))["weights"]
    fq = json.loads((ROOT/"results"/"fitted-q.json").read_text(encoding="utf-8"))["weights"]
    # Fix the candidates and development seeds before looking at held-out performance.
    candidates = {"policy_gradient":pg,"fitted_q":fq}
    jobs = [(6000+i,"learned",weights,False,False) for i in range(8) for weights in candidates.values()]
    runs,seconds = batch(worker,jobs,4)
    summary = {name: [r["score"] for r in runs[j::len(candidates)]] for j,name in enumerate(candidates)}
    chosen = max(summary,key=lambda k:sum(summary[k]))
    save(ROOT/"results"/"development.json",dict(seconds=seconds,scores=summary,selection=chosen,runs=runs))
    save(ROOT/"results"/"model.json",dict(policy=chosen,weights=candidates[chosen],period_ms=600,fish=0))
    print(summary,chosen,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["fit","dev"])
    p.add_argument("--worker",type=Path)
    args=p.parse_args()
    if args.mode=="fit":
        fit()
    else:
        dev(args.worker)
