"""Full-game counterfactual preferences under matched future draws."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import time
from token_rollout import BASE, RUN, Pool
from token_state import ObservationHistory, pack, simulation_state
from planning_env import PlanningEnv,END_FRAME
import numpy as np

def choices(e,base):
    ids,x=e.candidates(44)
    return ids,x,np.tanh(x @ base[:-1]) @ base[-1]

def explore(seed):
    rng=np.random.default_rng(seed)
    base=np.loadtxt(BASE,delimiter=",")
    e=PlanningEnv();e.reset(seed)
    hist=ObservationHistory()
    after=int(rng.integers(0,10500))
    for _ in range(800):
        ids,x,z=choices(e,base)
        s=simulation_state(e,hist,True)
        rank=np.argsort(-z)
        if len(ids)>1 and e.frame>=after: break
        e.step(ids[rank[0]])
        if e.frame>=END_FRAME:return None
    else: return None
    candidates=list(dict.fromkeys([*rank[:3],int(rng.integers(len(ids)))]))
    futures=rng.integers(1,2**31,size=6)
    returns=np.zeros((len(futures),len(candidates)),np.float32)
    for k,future in enumerate(futures):
        for j,opt in enumerate(candidates):
            alt=e.clone()
            alt.rng.seed(int(future))
            alt.step(ids[opt])
            while alt.frame<END_FRAME:
                li,_,scores=choices(alt,base)
                alt.step(li[int(scores.argmax())])
            returns[k,j]=alt.points
    x,a=pack(x,ids)
    return s,x,a,candidates,returns

def make_data(n,workers):
    start=time.perf_counter()
    with ProcessPoolExecutor(workers) as pool:
        records=[r for r in pool.map(explore,range(1890000,1890000+n),chunksize=3) if r is not None]
    states,x,actions,opt,ret=zip(*records)
    choices=np.full((len(records),4),-1)
    returns=np.full((len(records),6,4),np.nan,np.float32)
    for i,o in enumerate(opt):
        choices[i,:len(o)]=o
        returns[i,:,:len(o)]=ret[i]
    np.savez_compressed(RUN/"branches.npz",state=states,x=x,actions=actions,options=choices,returns=returns,
                        elapsed=time.perf_counter()-start,first_seed=1890000,sampled=n)
    print(n,len(records),np.isfinite(returns).sum(),flush=True)

def refine(names,batch,workers):
    from train_tokens import make_agent,write
    pool=Pool(batch,workers)
    try:
        import torch
        from token_policy import Policy
        torch.set_num_threads(1)
        device="cuda"
        base=np.loadtxt(BASE,delimiter=",").astype(np.float32)
        with np.load(RUN/"branches.npz") as src:
            data={k:src[k] for k in ("state","x","actions","options","returns")}
        pair=[]
        for i,(options,ret) in enumerate(zip(data["options"],data["returns"])):
            for a in range(len(options)):
                for b in range(a):
                    if options[a]<0 or options[b]<0:continue
                    gap=ret[:,a]-ret[:,b]
                    if abs(gap.mean())<35 or max(sum(gap>0),sum(gap<0))<4: continue
                    win,lose=(a,b) if gap.mean()>0 else (b,a)
                    pair.append((i,options[win],options[lose],min(2,abs(gap.mean())/125)))
        if not pair: raise ValueError("No branch signal")
        ix,win,lose,weight=np.asarray(pair).T
        ix=ix.astype(int); win=win.astype(int);lose=lose.astype(int)
        for name in names:
            ck=torch.load(RUN/name/"best.pt",map_location=device)
            net=Policy(ck["arch"],base).to(device)
            net.load_state_dict(ck["state"])
            state=data["state"].copy()
            if not ck["forecast"]:state[:,:,24:38]=0.
            st,x,ac=(torch.as_tensor(a,device=device) for a in (state,data["x"],data["actions"]))
            with torch.no_grad():anchor=net(st,x,ac)[0].softmax(1)
            agent=make_agent(net,device,"greedy",base,torch)
            opt=torch.optim.AdamW(net.parameters(),lr=.00012)
            rng=np.random.default_rng(3004)
            best=-np.inf
            curve=[]
            for epoch in range(11):
                if epoch:
                    for group in np.array_split(rng.permutation(len(ix)),int(np.ceil(len(ix)/96))):
                        sel=ix[group]
                        z,_=net(st[sel],x[sel],ac[sel])
                        r=torch.arange(len(group),device=device)
                        w=torch.as_tensor(weight[group],device=device)
                        loss=(w*torch.nn.functional.softplus(.5-z[r,win[group]]+z[r,lose[group]])).mean()
                        anchors=rng.integers(len(st),size=160)
                        current=net(st[anchors],x[anchors],ac[anchors])[0].log_softmax(1)
                        loss+=4.*torch.nn.functional.kl_div(current,anchor[anchors],reduction="batchmean")
                        opt.zero_grad(set_to_none=True);loss.backward()
                        torch.nn.utils.clip_grad_norm_(net.parameters(),.65);opt.step()
                if epoch in (0,1,3,6,10):
                    scores=np.concatenate([pool.run(range(i,i+batch),ck["forecast"],agent)[0][:,0]
                                          for i in range(1900000,1900000+3*batch,batch)])
                    mean=float(scores.mean())
                    curve.append(dict(epoch=epoch,mean=mean,scores=scores.tolist()))
                    if mean>best:
                        best=mean;selected=epoch
                        target=RUN/name/"refined.pt"
                        tmp=target.with_suffix(".tmp")
                        torch.save(dict(arch=ck["arch"],forecast=ck["forecast"],state=net.state_dict()),tmp)
                        tmp.replace(target)
                    write(RUN/name/"branch.json",dict(states=len(st),pairs=len(ix),curve=curve,selected=selected))
                    print(name,"branch",epoch,mean,flush=True)
    finally:pool.close()

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=("sample","fit"));p.add_argument("names",nargs="*")
    p.add_argument("--count",type=int,default=600);p.add_argument("--workers",type=int,default=4)
    p.add_argument("--batch",type=int,default=128)
    a=p.parse_args()
    if a.mode=="sample":make_data(a.count,a.workers)
    else:refine(a.names,a.batch,a.workers)
