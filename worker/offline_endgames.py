"""Re-label a small set of current-policy closing decisions all the way to the final score."""
import argparse
import json
import time
import numpy as np
from offline_preferences import BASELINE, EXPECTED, OUT
from search_core import END_FRAME, Inference, ObservationHistory, PlanningEnv, Position, atomic_npz, branch_matrix, digest, publish
from token_state import pack


def collect(net,first,n):
    rng=np.random.default_rng(first+337233)
    targets=(END_FRAME-(np.arange(5)[None,:]+rng.random((n,5)))*6*60).astype(int)[:,::-1]
    worlds=[];params=None
    for seed in range(first,first+n):
        e=PlanningEnv(parameters=params);params=e.params;e.reset(seed);worlds.append(Position(e,ObservationHistory()))
    cursor=np.zeros(n,int);live=list(range(n));roots=[];xx=[];points=[]
    while live:
        s,a,z,v=net.observe([worlds[i] for i in live]);next_live=[]
        for j,i in enumerate(live):
            p=worlds[i];e=p.env
            if cursor[i]<5 and e.frame>=targets[i,cursor[i]] and a[j,1]>=0:
                roots.append((i,p.fork(0),s[j],a[j],z[j],float(v[j])))
                actions,x=e.candidates(44);xx.append(pack(x,actions)[0].astype(np.float16));points.append(e.points)
                while cursor[i]<5 and e.frame>=targets[i,cursor[i]]:cursor[i]+=1
            e.step(int(a[j,z[j].argmax()]))
            if e.frame<END_FRAME:next_live.append(i)
        live=next_live
    realized=np.array([worlds[i].env.points-p for (i,*_),p in zip(roots,points)],np.float32)
    return roots,np.stack(xx),realized


def run(shards,seed,draws):
    net=Inference(BASELINE);folder=OUT/'endgame-labels'
    for shard in range(shards):
        file=folder/f'shard-{shard:04d}.npz';marker=file.with_suffix('.json')
        first=seed+shard*48
        if marker.exists():
            record=json.loads(marker.read_text())
            if record['first_seed']!=first or record['draws']!=draws or record['sha256']!=digest(file):raise ValueError(marker)
            continue
        start=time.monotonic();roots,x,actual=collect(net,first,48)
        rng=np.random.default_rng(first+438931)
        opts,returns,steps=branch_matrix(net,roots,8,draws,800,rng,diverse=True)
        if not np.allclose(np.mod(returns[np.isfinite(returns)],10),0):raise ValueError("Expected terminal scores")
        atomic_npz(file,state=np.stack([r[2] for r in roots]),ids=np.stack([r[3] for r in roots]),x=x,
            logits=np.stack([r[4] for r in roots]),seeds=np.array([first+r[0] for r in roots]),
            frame=np.array([r[1].env.frame for r in roots]),options=opts,returns=returns,actual_return=actual)
        publish(marker,dict(shard=shard,first_seed=first,episodes=48,roots=len(roots),draws=draws,policy=EXPECTED,
            branches=int(np.isfinite(returns).sum()),decisions=steps,seconds=time.monotonic()-start,sha256=digest(file)))
        print(shard,len(roots),round(time.monotonic()-start,1),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--shards',type=int,default=32);p.add_argument('--seed',type=int,default=10200000)
    p.add_argument('--draws',type=int,default=6);args=p.parse_args();run(args.shards,args.seed,args.draws)
