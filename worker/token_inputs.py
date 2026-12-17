"""Sensitivity of trained policies to their additional, observable token channels."""
from token_rollout import RUN,BASE,Pool
from token_evaluation import paired
from train_tokens import make_agent,write
import numpy as np

def mask(s,group):
    if group=="forecast": s[:,10:,24:38]=0
    if group=="refills": s[:,1:10,1:3]=0  # all nine availability flags and elapsed times
    if group=="tray": s[:,1:8,6:17]=0     # layout and number of slices
    if group=="plates": s[:,10:,:18]=0    # target counts, served progress, open flags/age
    if group=="resources": s[:,8:10,:6]=0 # shared rice and seaweed
    if group=="cursors":
        s[:,0,3:6]=0;s[:,10:,2]=0
    if group=="refill_age": s[:,1:10,2]=0
    if group=="time": s[:,0,:2]=0
    if group=="board": s[:,0,6:18]=0
    if group=="all":
        s.fill(0)
    return s

def run(pool,n,raw=False):
    import torch
    from token_policy import Policy
    torch.set_num_threads(1)
    base=np.loadtxt(BASE,delimiter=",").astype(np.float32)
    result=dict(first_seed=1940000,count=n,reference="unmodified checkpoint, same seeds",arms={})
    studies=(("transformer-with-long",("full","forecast")),
             ("transformer-without-long",("full","refills","tray","plates","resources","cursors","all")))
    if raw: studies=(("raw-observation-30k",("full","refills","refill_age","tray","plates","resources","cursors","time","board")),)
    for name,groups in studies:
        ck=torch.load(RUN/name/("best.pt" if raw else "refined.pt"),map_location="cuda")
        model=Policy(ck["arch"],base).cuda().eval()
        model.load_state_dict(ck["state"])
        agent=make_agent(model,"cuda","greedy",base,torch)
        out={}
        for group in groups:
            def act(s,x,a):return agent(mask(s,group),x,a)
            scores=np.concatenate([pool.run(range(i,i+pool.n),ck["forecast"],act)[0][:,0]
                                   for i in range(1940000,1940000+n,pool.n)])
            if group=="full":reference=scores.copy()
            out[group]=dict(mean=float(scores.mean()),change=paired(scores,reference),scores=scores.tolist())
        result["arms"][name]=out
        write(RUN/("raw-inputs.json" if raw else "inputs.json"),result)
        print(name,{k:round(v["change"]["mean"],1) for k,v in out.items()},flush=True)

def components(pool,n):
    import torch
    from token_policy import Policy
    torch.set_num_threads(1)
    base=np.loadtxt(BASE,delimiter=",").astype(np.float32)
    ck=torch.load(RUN/"transformer-without-long/refined.pt",map_location="cuda")
    net=Policy("transformer",base).cuda().eval()
    net.load_state_dict(ck["state"])
    prior=net.prior.detach().cpu().numpy().copy()
    out={}
    def score(name,actor):
        values=np.concatenate([pool.run(range(i,i+pool.n),False,actor)[0][:,0] for i in range(1940000,1940000+n,pool.n)])
        out[name]=dict(mean=float(values.mean()),scores=values.tolist())
        return values
    full=score("full",make_agent(net,"cuda","greedy",base,torch))
    score("stage4",make_agent(None,"cpu","teacher",base,torch))
    score("trained_prior_only",make_agent(None,"cpu","teacher",prior,torch))
    with torch.no_grad():net.prior.copy_(torch.from_numpy(base))
    score("stage4_plus_trained_residual",make_agent(net,"cuda","greedy",base,torch))
    for v in out.values():v["change_vs_full"]=paired(v["scores"],full)
    write(RUN/"components.json",dict(first_seed=1940000,n=n,arms=out))
    print({k:round(v["change_vs_full"]["mean"],2) for k,v in out.items()},flush=True)

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--components",action="store_true");p.add_argument("--raw",action="store_true");args=p.parse_args()
    pool=Pool(96,4)
    try:
        if args.components: components(pool,576)
        else: run(pool,576,args.raw)
    finally:pool.close()
