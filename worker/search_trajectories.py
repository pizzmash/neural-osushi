"""Collect search-policy decisions along on-policy trajectories, including counterfactuals."""
import argparse
import json
import time
import numpy as np
from search_core import RUN,END_FRAME,Inference,PlanningEnv,Position,ObservationHistory,atomic_npz,branch_matrix,check_time,digest,publish
from search_data import audit

def generate(net,seeds,args,salt):
    rng=np.random.default_rng(salt)
    cores=[];last=np.full(len(seeds),-1);params=None
    for seed in seeds:
        e=PlanningEnv(parameters=params);params=e.params;e.reset(int(seed));cores.append(Position(e,ObservationHistory()))
    data={k:[] for k in ("state","ids","logits","value","frame","seeds","options","returns","actual_return")}
    owner=[];root_points=[];switches=steps=screen_branches=screen_steps=0;active=list(range(len(seeds)))
    while active:
        pending=[]
        while active:
            check_time()
            s,a,z,v=net.observe([cores[i] for i in active]);nxt=[]
            for j,i in enumerate(active):
                p=cores[i];e=p.env;progress=e.frame*args.slots/END_FRAME
                slot=min(int(progress),args.slots-1);n=int((a[j]>=0).sum())
                if slot>last[i] and n>=2:
                    hi=np.partition(z[j,:n],-2)[-2:]
                    if hi.max()-hi.min()<=4 or progress-slot>=.60:
                        last[i]=slot;pending.append((i,p,s[j],a[j],z[j],float(v[j])));continue
                e.step(int(a[j,z[j].argmax()]))
                if e.frame<END_FRAME:nxt.append(i)
            active=nxt
        if pending:
            chosen=None
            if args.screen_width:
                screened,scores,n=branch_matrix(net,pending,args.screen_width,args.screen_draws,args.screen_horizon,rng,False)
                screen_branches+=int(np.isfinite(scores).sum());screen_steps+=n;chosen=[]
                for columns,table in zip(screened,scores):
                    valid=columns>=0;columns=columns[valid];delta=table[valid]-table[:1]
                    gain=delta.mean(1)-.45*delta.std(1,ddof=1)/np.sqrt(args.screen_draws)
                    ranking=1+np.argsort(-gain[1:],kind='stable')
                    chosen.append(columns[np.r_[0,ranking[:args.width-1]]])
            opt,q,count=branch_matrix(net,pending,args.width,args.draws,args.horizon,rng,False,option_sets=chosen)
            steps+=count
            for j,(i,p,s,a,z,v) in enumerate(pending):
                legal=opt[j]>=0;qs=q[j,legal];delta=qs-qs[:1]
                gain=delta.mean(1)-.45*delta.std(1,ddof=1)/np.sqrt(args.draws)
                k=int(gain.argmax()) if gain.max()>5 else 0
                switches+=k!=0
                for key,value in dict(state=s,ids=a,logits=z,value=v,frame=p.env.frame,seeds=seeds[i],
                                      options=opt[j],returns=q[j]).items():data[key].append(value)
                owner.append(i);root_points.append(p.env.points)
                execute=k if rng.random()<args.follow else 0
                p.env.step(int(a[opt[j,execute]]))
                if p.env.frame<END_FRAME:active.append(i)
    scores=np.array([p.env.points for p in cores])
    data["actual_return"]=scores[owner]-root_points
    data={k:np.stack(v) for k,v in data.items()}
    return data,dict(screen_branches=screen_branches,screen_decisions=screen_steps,search_policy_changes=switches,behavior_scores=scores.tolist(),decisions=steps,branches=int(np.isfinite(data["returns"]).sum()))

def run(args):
    net=Inference(args.model)
    sig={k:v for k,v in vars(args).items() if k not in ("name","offset","stride","shards","model")}
    sig.update(policy=digest(args.model),schedule="on-policy search clock slots; independent common futures")
    folder=RUN/args.name
    for shard in range(args.offset,args.shards,args.stride):
        check_time();mark=folder/f"shard-{shard:04}.json";dest=mark.with_suffix(".npz")
        if mark.exists():
            old=json.loads(mark.read_text())
            for k in ('screen_width','screen_draws','screen_horizon'):old['config'].setdefault(k,{'screen_width':0,'screen_draws':4,'screen_horizon':8}[k])
            if old["config"]!=sig or old["sha256"]!=digest(dest):raise ValueError("Completed trajectory shard differs")
            continue
        t=time.perf_counter();first=args.seed+args.count*shard
        data,more=generate(net,np.arange(first,first+args.count),args,first+3137789)
        atomic_npz(dest,**data)
        info=dict(config=sig,episodes=args.count,shard=shard,roots=len(data["frame"]),sha256=digest(dest),seconds=time.perf_counter()-t,
                  gpu=net.timing(),**audit(data["options"],data["returns"]),**more)
        publish(mark,info)
        print(args.name,shard,info["roots"],info["branches"],round(info["seconds"],1),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("--model",required=True);p.add_argument("--seed",type=int,required=True)
    p.add_argument("--count",type=int,default=32);p.add_argument("--shards",type=int,default=48)
    p.add_argument("--offset",type=int,default=0);p.add_argument("--stride",type=int,default=1)
    p.add_argument("--slots",type=int,default=40);p.add_argument("--width",type=int,default=4)
    p.add_argument("--draws",type=int,default=6);p.add_argument("--horizon",type=int,default=16);p.add_argument("--follow",type=float,default=.85)
    p.add_argument('--screen-width',type=int,default=0);p.add_argument('--screen-draws',type=int,default=4)
    p.add_argument('--screen-horizon',type=int,default=8);run(p.parse_args())
