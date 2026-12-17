"""Residual stochastic policy over every controller action, optimized by episodic rewards."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import math
import os
import statistics
import numpy as np
from experiment import ROOT,save
from kitchen_pilot import rollout

OUT=ROOT/"results"
GUIDE=json.loads((OUT/"joint-model.json").read_text())["weights"]
SNAP=OUT/"kitchen-actor.npz"

def encoded(s, guide):
    # Per-slot ordering is retained. All observations come from this decision frame.
    cat=[]
    def hot(value,n):
        cat.extend(float(i==value) for i in range(n))
    hot(s["phase"],7)
    hot(guide,8)
    for name,n in (("tray_cursor",7),("fillet_cursor",10),("plate_cursor",4),
                   ("board_raw",8),("board_piece",8)):
        hot(s[name]+(1 if name.startswith("board") else 0),n)
    waiting=[s[f"fillet_{i}"] for i in range(10)]
    for v in waiting: hot(v+1,8)
    wanted=[]
    for i in range(4):
        for j in range(3):
            for key,n in (("want",8),("style",5),("served",8),("served_style",5)):
                v=s[f"{key}_{i}_{j}"]
                hot(v+1,n)
                if key=="want": wanted.append(v)
    fish=s["board_raw"]
    filled=sum(v>=0 for v in waiting)
    stock=waiting.count(fish) if fish>=0 else 0
    local=[1.,s["time_ms"]/180000,filled/10,stock/10,min(5,stock)/5,
           float(stock==0),float(stock==1),float(stock==2),float(stock>=3),
           wanted.count(fish)/12 if fish>=0 else 0,s["rice"]/14,s["nori"]/6,
           s["rice_refill"],s["nori_refill"],s["raw_refilling"],s["busy"],
           s["board_making"],s["board_moving"],min(1,s["board_raw_count"]/10),
           float(s["rice"]<=2),float(s["time_ms"]<30000)]
    phase=s["phase"]
    x=np.asarray(cat+local+[z if k==phase else 0. for k in range(7) for z in local]+
                 [min(1,s[f"raw_{i}"]/10) for i in range(7)]+
                 [s[f"raw_refill_{i}"] for i in range(7)],dtype=np.float64)
    return x

def logits_for(s,guide,x,w):
    z=w@x
    z[guide]+=4.5
    # Keep both ordinary cutting-board actions competitive after a slice is ready.
    # Stock level, orders, refill and time can then change which action wins.
    if s["phase"]==3 and s["board_raw"]>=0 and guide==6 and s["board_raw_count"]>0:
        stock = sum(s[f"fillet_{i}"] == s["board_raw"] for i in range(10))
        z[5]+=4.5 + 0.35*(1.5-stock)
    return z

def episode(worker,w,seed,explore,visible=False,paired=False):
    rng=np.random.default_rng(seed+24517)
    def act(s,info):
        g=info["guide"]
        x=encoded(s,g)
        z=logits_for(s,g,x,w)
        mass=np.exp(z-z.max())
        prob=mass/mass.sum()
        a=int(rng.choice(8,p=prob) if explore else z.argmax())
        # A small critic predicts return from the phase, clock and inventory.
        value_x=np.array([1.,s["time_ms"]/180000,s["score"]/2000,s["rice"]/14,
                          sum(s[f"fillet_{i}"]>=0 for i in range(10))/10]+
                         [float(s["phase"]==i) for i in range(7)])
        return a,(x,a,prob,value_x,g)
    result,steps=rollout(worker,seed,act,visible,paired,GUIDE,record=True)
    result["non_guide_actions"]=sum(a!=g for (x,a,p,v,g),r in steps)
    result["action_counts"]=np.bincount([a for (x,a,p,v,g),r in steps],minlength=8).tolist()
    return result,steps

def dimensions():
    fields=json.loads((OUT/'kitchen-schema.json').read_text())['fields']
    return len(encoded(dict.fromkeys(fields,0),0))

def checkpoint(path,**arrays):
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,**arrays)
    tmp.replace(path)

def train(worker,epochs):
    curve_file=OUT/"kitchen-learning.json"
    if SNAP.exists():
        with np.load(SNAP) as snap:
            w,m,v=(snap[k] for k in ("weights","m","v"))
            start=int(snap["epoch"])
            curve=json.loads(str(snap["curve"]))
    else:
        w=np.zeros((8,dimensions()))
        m=np.zeros_like(w)
        v=np.zeros_like(w)
        start=0
        curve=[]
    for k in range(start,epochs):
        with ThreadPoolExecutor(4) as pool:
            batch=list(pool.map(lambda i:episode(worker,w,3000+4*k+i,True),range(4)))
        data=[]
        for _,trajectory in batch:
            ret=0.
            for item,r in reversed(trajectory):
                ret=r/100.+.98*ret
                data.append((*item,ret))
        x=np.stack([d[0] for d in data])
        critic=np.stack([d[3] for d in data])
        target=np.array([d[-1] for d in data])
        value=np.linalg.solve(critic.T@critic+np.eye(critic.shape[1])*2,critic.T@target)
        adv=target-critic@value
        adv=(adv-adv.mean())/(adv.std()+1e-6)
        errors=-np.stack([d[2] for d in data])
        errors[np.arange(len(data)),[d[1] for d in data]]+=1
        grad=(errors*adv[:,None]).T@x/len(data)
        m=.9*m+.1*grad
        v=.999*v+.001*grad**2
        w+=.005*(m/(1-.9**(k+1)))/(np.sqrt(v/(1-.999**(k+1)))+1e-7)
        row=dict(epoch=k+1,runs=[r for r,_ in batch])
        curve.append(row)
        checkpoint(SNAP,weights=w,m=m,v=v,epoch=k+1,curve=json.dumps(curve))
        if (k+1)%3==0: checkpoint(OUT/f"kitchen-epoch-{k+1}.npz",weights=w)
        save(curve_file,curve)
        print("epoch",k+1,"mean",statistics.mean(r["score"] for r,_ in batch),flush=True)

def compare_models(worker,epochs,count):
    paths=[OUT/f"kitchen-epoch-{k}.npz" for k in epochs]
    models=[np.load(p)["weights"] for p in paths]
    jobs=[(j,6700+i) for i in range(count) for j in range(len(models))]
    with ThreadPoolExecutor(4) as pool:
        runs=list(pool.map(lambda job:episode(worker,models[job[0]],job[1],False)[0],jobs))
    means=[statistics.mean(r["score"] for r in runs[j::len(models)]) for j in range(len(models))]
    best=int(np.argmax(means))
    checkpoint(OUT/"kitchen-selected.npz",weights=models[best])
    save(OUT/"kitchen-development.json",dict(epochs=epochs,means=means,selected=epochs[best],runs=runs))
    print(means,epochs[best],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","dev","evaluate","watch"])
    parser.add_argument("worker",type=Path)
    parser.add_argument("--epochs",type=int,default=9)
    parser.add_argument("--count",type=int,default=8)
    parser.add_argument("--seed",type=int,default=8800)
    a=parser.parse_args()
    if a.mode=="train": train(a.worker,a.epochs)
    elif a.mode=="dev": compare_models(a.worker,list(range(3,a.epochs+1,3)),a.count)
    else:
        w=np.load(OUT/"kitchen-selected.npz")["weights"]
        if a.mode=="watch":
            result,_=episode(a.worker,w,a.seed,False,visible=True)
            save(OUT/f"kitchen-visible-{a.seed}.json",result)
            print(result["score"],flush=True)
        else:
            with ThreadPoolExecutor(4) as pool:
                runs=list(pool.map(lambda i:episode(a.worker,w,a.seed+i,False)[0],range(a.count)))
            save(OUT/"kitchen-held-out.json",runs)
            print([r["score"] for r in runs],flush=True)
