"""Held-out seed-paired policy evaluation, including tail risk and kitchen behavior."""
import argparse
import hashlib
import json
import re
from token_rollout import BASE, RUN, METRICS, Pool
from train_tokens import make_agent
import numpy as np

def save_evaluation(path, data):
    payload=json.dumps(data,indent=2,allow_nan=False)
    # A complete seed's numeric metrics fit on one line, directly below the schema.
    numeric_row=r"\[\n(?:[ \t]+-?\d[\d.eE+-]*,?\n){2,34}[ \t]*\]"
    payload=re.sub(numeric_row,lambda m: "".join(m.group().split()),payload)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(payload+"\n",encoding="utf-8")
    tmp.replace(path)

def paired(a,b):
    delta=np.array(a,dtype=float)-np.array(b,dtype=float)
    rng=np.random.default_rng(7381)
    boot=np.concatenate([delta[rng.integers(len(delta),size=(250,len(delta)))].mean(1) for _ in range(40)])
    return dict(mean=float(delta.mean()),ci95=np.quantile(boot,[.025,.975]).tolist(),
                wins=int((delta>0).sum()),ties=int((delta==0).sum()),losses=int((delta<0).sum()))

def summary(a):
    col={name:a[:,j] for j,name in enumerate(METRICS)}
    s=col["score"]
    return dict(mean=float(s.mean()),median=float(np.median(s)),sd=float(s.std()),minimum=int(s.min()),
                p01=float(np.quantile(s,.01)),p05=float(np.quantile(s,.05)),maximum=int(s.max()),
                long_wait_episode_pct=float((col["long_waits"]>0).mean()*100),
                mean_behavior={k:float(v.mean()) for k,v in col.items() if k!="score"})

def evaluate(args,pool):
    import torch
    from token_policy import Policy
    torch.set_num_threads(1)
    base=np.loadtxt(BASE,delimiter=",").astype(np.float32)
    result=dict(first_seed=args.seed,count=args.count,metrics=METRICS,arms={})
    scores={}
    for name in args.models:
        if name=="stage-4":
            decide=make_agent(None,"cuda","teacher",base,torch)
            forecast=False
            file=BASE
        else:
            file=RUN/name
            ck=torch.load(file,map_location="cuda")
            net=Policy(ck["arch"],base).cuda();net.load_state_dict(ck["state"]);net.eval()
            decide=make_agent(net,"cuda","greedy",base,torch)
            forecast=ck["forecast"]
        records=np.concatenate([pool.run(range(start,start+args.batch),forecast,decide)[0]
                                for start in range(args.seed,args.seed+args.count,args.batch)])
        result["arms"][name]=dict(**summary(records),sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                                 per_seed=records.tolist())
        scores[name]=records[:,0]
        result["paired"]={f"{a} vs {b}":paired(scores[a],scores[b]) for i,a in enumerate(scores) for b in list(scores)[:i]}
        save_evaluation(RUN/(args.output+".json"),result)
        print(name,summary(records)["mean"],flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("models",nargs="+")
    p.add_argument("--seed",type=int,default=1930000);p.add_argument("--count",type=int,default=1536)
    p.add_argument("--batch",type=int,default=128);p.add_argument("--workers",type=int,default=5)
    p.add_argument("--output",default="holdout")
    args=p.parse_args()
    if args.count%args.batch: p.error("Choose a whole number of batches")
    pool=Pool(args.batch,args.workers)
    try:evaluate(args,pool)
    finally:pool.close()
