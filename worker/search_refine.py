"""Screen legal moves with shallow search, then measure independent terminal outcomes."""
import argparse
import json
import time
import numpy as np
from search_core import OPTIONS,RUN,Inference,atomic_npz,branch_matrix,check_time,collect_positions,digest,publish
from search_data import audit
from search_planner import Config,Planner

def propose(net,roots,rng,width,draws,tree_fraction):
    # Never reuse the screening futures for the terminal estimates used in training.
    indices,q,screen_steps=branch_matrix(net,roots,OPTIONS,draws,8,rng,False)
    select=np.flatnonzero(rng.random(len(roots))<tree_fraction)
    tree=Planner(net,Config("puct",width=4,budget=24,depth=4,horizon=4))
    plans={}
    if len(select):
        seeds=rng.integers(1,2**62,size=len(select))
        actions=tree.choose([roots[i] for i in select],[np.random.default_rng(v) for v in seeds])
        plans=dict(zip(select,actions))
    chosen=[]
    for i,r in enumerate(roots):
        ids=r[3];valid=indices[i]>=0
        idx=indices[i,valid];v=q[i,valid]
        if len(idx)<=width:
            chosen.append(idx);continue
        gains=v-v[:1]
        gain=gains.mean(1)-.45*gains.std(1,ddof=1)/np.sqrt(draws)
        order=idx[np.argsort(-gain,kind="stable")]
        proposed=[idx[0],order[0],order[1]]
        if i in plans:proposed.append(int(np.flatnonzero(ids==plans[i])[0]))
        # Always leave some representation for actions disfavoured by the incumbent.
        proposed.extend((idx[1],int(rng.choice(idx[2:])),idx[-1],*order))
        chosen.append(np.asarray(list(dict.fromkeys(proposed))[:width]))
    return chosen,dict(screen_branches=int(np.isfinite(q).sum()),screen_decisions=screen_steps,tree=tree.stats())

def run(a):
    net=Inference(a.model);folder=RUN/a.name
    sig=dict(seed=a.seed,count=a.count,draws=a.draws,width=a.width,screen=a.screen,tree_fraction=a.tree_fraction,
             closing_fraction=a.closing_fraction,policy=digest(a.model),horizon=800)
    for shard in range(a.offset,a.shards,a.stride):
        check_time();mark=folder/f"shard-{shard:04}.json";p=mark.with_suffix(".npz")
        if mark.exists():
            record=json.loads(mark.read_text())
            if record["config"]!=sig or record["sha256"]!=digest(p):raise ValueError("Completed shard differs")
            continue
        t=time.perf_counter();first=a.seed+a.count*shard;seeds=np.arange(first,first+a.count)
        roots=collect_positions(net,seeds,first+231119,a.closing_fraction)
        chosen,extra=propose(net,roots,np.random.default_rng(first+873461),a.width,a.screen,a.tree_fraction)
        options,q,steps=branch_matrix(net,roots,a.width,a.draws,800,np.random.default_rng(first+446699),option_sets=chosen)
        atomic_npz(p,state=np.stack([r[2] for r in roots]),ids=np.stack([r[3] for r in roots]),logits=np.stack([r[4] for r in roots]),
                   value=np.array([r[5] for r in roots],np.float32),frame=np.array([r[1].env.frame for r in roots]),
                   seeds=np.array([seeds[r[0]] for r in roots]),options=options,returns=q)
        record=dict(config=sig,shard=shard,roots=len(roots),episodes=a.count,branches=int(np.isfinite(q).sum()),
                    decisions=steps,seconds=time.perf_counter()-t,sha256=digest(p),gpu=net.timing(),**extra,**audit(options,q))
        publish(mark,record)
        print(a.name,shard,record["roots"],record["branches"],round(record["seconds"],1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--model",required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--shards",type=int,default=48);p.add_argument("--offset",type=int,default=0);p.add_argument("--stride",type=int,default=1)
    p.add_argument("--count",type=int,default=96);p.add_argument("--draws",type=int,default=24);p.add_argument("--screen",type=int,default=4)
    p.add_argument("--width",type=int,default=5);p.add_argument("--tree-fraction",type=float,default=.25);p.add_argument("--closing-fraction",type=float,default=.30)
    run(p.parse_args())
