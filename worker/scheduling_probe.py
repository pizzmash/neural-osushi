"""Inspect real decisions during seaweed shortages and contested last-shrimp opportunities."""
import argparse
from collections import Counter
from pathlib import Path
from experiment import save
from kitchen_env import KitchenEnv
from schedule_eval import OUT, model


def remaining_orders(s):
    out=Counter()
    for i in range(4):
        if not s[f"open_{i}"]:
            continue
        requested=Counter((s[f"want_{i}_{j}"],s[f"style_{i}_{j}"]) for j in range(3) if s[f"want_{i}_{j}"]>=0)
        served=Counter((s[f"served_{i}_{j}"],s[f"served_style_{i}_{j}"]) for j in range(3) if s[f"served_{i}_{j}"]>=0)
        if sum(served.values())>=3: continue
        for (f,_),n in (requested-served).items(): out[f]+=n
    return out


def probe(worker,seed,name):
    policy=model(name)
    total_wait=alternatives_wait=0.
    examples=[]
    shrimp_examples=[]
    contested=False
    with KitchenEnv(worker,period_ms=policy["period_ms"],menu=policy) as env:
        s,info=env.reset(seed)
        while True:
            a=info["guide"]
            nxt,_,done,_,info=env.step(a)
            dt=(s["time_ms"]-nxt["time_ms"])/1000
            serving=remaining_orders(s)
            stocked=[s[f"fillet_{j}"] for j in range(10)]
            if s["nori"]==0 and s["rice"]>0 and s["phase"]==1 and s["board_raw"] in (3,4):
                total_wait+=dt
                possible=[f for f,n in serving.items() if f not in (3,4) and n and
                          (f in stocked or (s[f"raw_{f}"]>0 and (f>=3 or -1 in stocked)))]
                if possible: alternatives_wait+=dt
                if len(examples)<8 and (not examples or examples[-1]["time_ms"]-s["time_ms"]>=1500):
                    examples.append(dict(time_ms=s["time_ms"],action=a,busy=s["busy"],fish=s["board_raw"],alternatives=possible))
            opportunity=(s["phase"] in (2,4,1) and s["raw_5"]==1 and stocked.count(0)>=2
                         and serving[5]>0 and serving[0]>=2 and s["rice"]>0)
            if opportunity and not contested:
                shrimp_examples.append(dict(time_ms=s["time_ms"],score=s["score"],rice=s["rice"],tuna_ready=stocked.count(0)))
            contested=opportunity
            s=nxt
            if done: break
        return dict(seed=seed,variant=name,score=env.result["score"],nori_wait_s=total_wait,
                    nori_wait_with_other_orders_s=alternatives_wait,nori_samples=examples,shrimp_tuna_cases=shrimp_examples)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    p.add_argument("--seed",type=int,default=12400)
    args=p.parse_args()
    rows=[probe(args.worker,args.seed,name) for name in ("previous","available","both")]
    save(OUT/"scheduling-probe.json",rows)
    print([(r["variant"],r["score"],r["nori_wait_s"],r["nori_wait_with_other_orders_s"]) for r in rows])
