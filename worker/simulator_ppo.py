"""Learn strategic decisions from complete independent-simulator episodes."""
import os
from pathlib import Path
os.environ["OPENBLAS_NUM_THREADS"]="1"
os.environ["OMP_NUM_THREADS"]="1"
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import time
import numpy as np

from experiment import save
from planning_env import CAP, END_FRAME, HZ, OUT, PlanningEnv
from transfer_selection import scores
from transfer_study import comparison

PARENT = OUT/"strategy-input-stock.csv"
RUN_NAME=os.environ.get("SUSHI_LEARNING_RUN","sim-ppo-v1")
if not RUN_NAME or RUN_NAME in (".","..") or Path(RUN_NAME).name!=RUN_NAME:
    raise ValueError("Choose a single directory name for the learning run")
RUN = OUT/RUN_NAME
STAGES = (8,24,48)
BATCH = 192
DEV = list(range(870000,870128))
TEST = list(range(880000,881024))
WATCH_SEED = 120804440


def model_path(stage):
    return RUN/f"stage-{stage}.csv"


def write_model(path, weights):
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="ascii",newline="\n") as target:
        np.savetxt(target,weights,delimiter=",",fmt="%.12g")
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def critic_state(e):
    # Privileged state is used only to reduce training variance. The deployed actor sees its usual features.
    remain=(END_FRAME-e.frame)/END_FRAME
    credit=sum(arg for t,_,_,kind,arg in e._queue if kind=="points" and t<=END_FRAME)/100
    return [1,remain,remain*remain,min(1,18*remain),min(1,6*remain),
            credit,int(e.board>=0),len([x for x in e.fillets if x>=0])/10,
            *[v/c for v,c in zip(e.stock,CAP)],
            *[0 if f is None else max(0,f-e.frame)/1000 for f in e.due_frame],
            *[e.fillets.count(f)/6 for f in range(3)],
            *[len(x)/3 for x in e.given],*[int(x is None) for x in e.orders]]


def behavior_summary():
    return dict(serves=0,preps=0,waits=0,cut_more=0,leave=0,continued_with_rice=0,
                cut_choices_with_rice=0,wrong=0,deliveries=0)


def count_action(stats,e,action):
    if action>=32 and e.stock[7]>0:
        stats["cut_choices_with_rice"]+=1
        stats["continued_with_rice"]+=int(action==33)
    name="serves" if action<28 else "preps" if action<31 else ("waits","leave","cut_more")[action-31]
    stats[name]+=1


def collect(net,seeds,rng,temperature):
    features=[]; indices=[]; probabilities=[]; actions=[]; rewards=[]; durations=[]; states=[]
    episodes=[]; totals=[]; behavior=behavior_summary()
    dims=len(net)-1
    e=PlanningEnv()
    for seed in seeds:
        e.reset(int(seed))
        start=len(indices)
        while e.frame<END_FRAME:
            ids,x=e.candidates(dims)
            x=x.astype(np.float32)
            logits=(np.tanh(x@net[:-1])@net[-1])/temperature
            weights=np.exp(logits-logits.max(),dtype=np.float64)
            cdf=np.cumsum(weights)
            j=min(len(ids)-1,int(np.searchsorted(cdf,rng.random()*cdf[-1],side="right")))
            states.append(critic_state(e))
            features.append(x); indices.append(j); probabilities.append(weights[j]/cdf[-1]); actions.append(ids[j])
            frame=e.frame
            count_action(behavior,e,ids[j])
            _,reward,_,_,_=e.step(ids[j])
            if e.frame<=frame:
                raise RuntimeError("An accepted strategic decision must advance time")
            rewards.append(reward/100); durations.append((e.frame-frame)/HZ)
        stop=len(indices)
        assert e.points==round(sum(rewards[start:stop])*100)
        episodes.append((start,stop));totals.append(e.points)
        behavior["wrong"]+=e.wrong;behavior["deliveries"]+=e.deliveries
    return dict(x=features,choice=np.asarray(indices),old=np.asarray(probabilities,np.float32),
                actions=np.asarray(actions),rewards=np.asarray(rewards),dt=np.asarray(durations),
                states=np.asarray(states),episodes=episodes,totals=totals,behavior=behavior)


def advantages(data,lam):
    s=data["states"];rewards=data["rewards"];dt=data["dt"];eps=data["episodes"]
    target=np.zeros_like(rewards); out=np.zeros_like(target)
    for a,b in eps:target[a:b]=np.cumsum(rewards[a:b][::-1])[::-1]
    for fold in (0,1):
        train=np.concatenate([np.arange(a,b) for a,b in eps[1-fold::2]])
        x=s[train]; beta=np.linalg.solve(x.T@x+np.eye(x.shape[1])*.25,x.T@target[train])
        values=s@beta
        for a,b in eps[fold::2]:
            next_value=trace=0.
            for i in range(b-1,a-1,-1):
                delta=rewards[i]+next_value-values[i]
                trace=delta+lam**dt[i]*trace
                out[i]=trace;next_value=values[i]
    return ((out-out.mean())/(out.std()+1e-8)).astype(np.float32)


def padded(rows):
    width=max(len(x) for x in rows)
    x=np.zeros((len(rows),width,rows[0].shape[1]),np.float32)
    mask=np.zeros(x.shape[:2],bool)
    for j,r in enumerate(rows):
        x[j,:len(r)]=r; mask[j,:len(r)]=True
    return x,mask


def policy(x,mask,net,temp):
    h=np.tanh(x@net[:-1])
    logits=np.where(mask,(h@net[-1])/temp,-1e9)
    p=np.exp(logits-logits.max(axis=1,keepdims=True))
    p/=p.sum(axis=1,keepdims=True)
    return h,p


def update(net,data,rng,m,v,t,lr,temp):
    adv=advantages(data,.965)
    raw=data["x"]; n=len(raw);old=data["old"]; chosen=data["choice"]
    # Keep the padding local to batches. No invalid actions enter the softmax.
    ref=net.copy(); metrics=None
    for epoch in range(4):
        for ids in np.array_split(rng.permutation(n),int(np.ceil(n/384))):
            x,mask=padded([raw[i] for i in ids])
            h,p=policy(x,mask,net,temp)
            rows=np.arange(len(ids)); picks=chosen[ids]
            ratio=p[rows,picks]/old[ids]
            active=np.where(adv[ids]>=0,ratio<=1.2,ratio>=.8)
            dz=p.copy(); dz[rows,picks]-=1
            dz*=((adv[ids]*ratio*active)/len(ids))[:,None]
            dh=(dz[:,:,None]/temp)*net[-1]*(1-h*h)
            grad=np.empty_like(net)
            grad[:-1]=x.reshape(-1,x.shape[-1]).T@dh.reshape(-1,net.shape[1])
            grad[-1]=np.einsum("ij,ijk->k",dz,h)/temp
            norm=float(np.linalg.norm(grad));grad*=min(1.,.65/max(1e-12,norm))
            m*=.9;m+=.1*grad;v*=.999;v+=.001*grad*grad;t+=1
            net-=lr*(m/(1-.9**t))/(np.sqrt(v/(1-.999**t))+1e-8)
        # A fixed, uniformly spaced sample of the rollout evaluates actual categorical KL.
        audit=np.arange(0,n,max(1,n//1024))
        ax,mask=padded([raw[i] for i in audit]); _,p0=policy(ax,mask,ref,temp);_,p1=policy(ax,mask,net,temp)
        err=float(np.max(abs(p0[np.arange(len(audit)),chosen[audit]]-old[audit])))
        if err>2e-5: raise ValueError(f"Behaviour probability mismatch {err}")
        kl=float(np.mean(np.sum(p0*np.log((p0+1e-20)/(p1+1e-20)),axis=1)))
        ratio=p1[np.arange(len(audit)),chosen[audit]]/old[audit]
        metrics=dict(epochs=epoch+1,kl=kl,clip_fraction=float(np.mean(np.abs(ratio-1)>.2)),
                     behavior_error=err,entropy=float(-np.mean(np.sum(p0*np.log(p0+1e-20),axis=1))))
        if kl>.018:break
    return t,metrics


def watch(stage):
    from strategy_experiment import game, working_player
    from trial import EpisodeStopped
    try:
        result=game(working_player(),WATCH_SEED,model_path(stage),visible=True,audio=True)
    except EpisodeStopped:
        return dict(stage=stage,stopped=True)
    return dict(result,stage=stage,model=model_path(stage).name)


def quick_eval(net, seeds):
    return scores(net,seeds).tolist()


def run_training(show):
    RUN.mkdir(parents=True,exist_ok=True)
    progress=RUN/"learning.json"
    if progress.exists():raise FileExistsError("Published training run already exists")
    rng=np.random.default_rng(7712003)
    net=np.loadtxt(PARENT,delimiter=",").astype(np.float32);parent=net.copy()
    m=np.zeros_like(net);v=m.copy();opt_steps=0
    parent_dev=quick_eval(parent,DEV)
    report=dict(parent=PARENT.name,actor_shape=list(net.shape),batch_size=BATCH,stage_ends=STAGES,
                reward="change in official score / 100",gamma=1,lambda_per_second=.965,clip=.2,
                train_seed_start=900000,development_seeds=DEV,parent_dev=parent_dev,
                curve=[],stages=[])
    wins=[];stage_best=None;train_seconds=0.;nsteps=0
    with ThreadPoolExecutor(1) as viewers:
        previous=None
        def screen(stage,prev):
            if prev is not None and prev.result().get("stopped"): return dict(stage=stage,stopped=True)
            result=watch(stage)
            save(RUN/f"watch-{stage}.json",result)
            return result
        for it in range(1,STAGES[-1]+1):
            start=time.perf_counter()
            stage=1+sum(it>end for end in STAGES)
            temp=(1.0,.9,.8)[stage-1]
            lr=(.0010,.00075,.0005)[stage-1]
            seed0=900000+(it-1)*BATCH
            data=collect(net,range(seed0,seed0+BATCH),rng,temp)
            rollout_seconds=time.perf_counter()-start
            opt_steps,metrics=update(net,data,rng,m,v,opt_steps,lr,temp)
            batch_seconds=time.perf_counter()-start;train_seconds+=batch_seconds
            nsteps+=len(data["choice"])
            rec=dict(iteration=it,stage=stage,training_episodes=it*BATCH,decisions=nsteps,
                     rollout_mean=float(np.mean(data["totals"])),rollout_sd=float(np.std(data["totals"])),
                     learning_rate=lr,temperature=temp,rollout_seconds=rollout_seconds,
                     update_seconds=batch_seconds-rollout_seconds,episodes_per_second=BATCH/batch_seconds,
                     behavior=data["behavior"],**metrics)
            if it%2==0:
                result=quick_eval(net,DEV)
                rec.update(development_mean=float(np.mean(result)),development_delta=float(np.mean(np.array(result)-parent_dev)))
                if stage_best is None or np.mean(result)>np.mean(stage_best[2]):
                    stage_best=(it,net.copy(),result)
            report["curve"].append(rec)
            if it in STAGES:
                best_it,weights,result=stage_best
                write_model(model_path(stage),weights)
                wins.append(weights);stage_best=None
                report["stages"].append(dict(stage=stage,iteration=best_it,dev_scores=result,
                    vs_parent=comparison(result,parent_dev),hidden_change=float(np.linalg.norm(weights[:-1]-parent[:-1])),
                    output_change=float(np.linalg.norm(weights[-1]-parent[-1]))))
                if show: previous=viewers.submit(screen,stage,previous)
            save(progress,report)
            print(it,rec["training_episodes"],round(rec["rollout_mean"],1),rec.get("development_delta"),flush=True)
        selected=1+int(np.argmax([sum(s["dev_scores"]) for s in report["stages"]]))
        # Lock the choice before opening the final simulator set.
        report.update(selected_stage=selected,training_seconds=train_seconds,decisions=nsteps)
        save(progress,report)
        reference=quick_eval(parent,TEST)
        final=dict(seeds=TEST,parent=reference,selected=selected,stages={})
        for stage,weights in enumerate(wins,1):
            actual=quick_eval(weights,TEST)
            final["stages"][stage]=dict(scores=actual,vs_parent=comparison(actual,reference))
        save(RUN/"holdout.json",final)
        print("heldout",[(k,v["vs_parent"]) for k,v in final["stages"].items()],flush=True)
        if previous is not None:previous.result()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    p.add_argument("--show-stage",type=int,choices=(1,2,3,4))
    args=p.parse_args()
    if args.show_stage: print(watch(args.show_stage))
    else:run_training(args.watch)
