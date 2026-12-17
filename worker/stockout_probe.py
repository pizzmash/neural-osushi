"""Reach a shortage using only correct deliveries, then hand control to the tested policy."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from kitchen_env import KitchenEnv
from scheduling_probe import remaining_orders
from prep_search import read, policy, working_player, OUT, save

def open_plates(s,fish):
    options=[]
    for i in range(4):
        if not s[f"open_{i}"]: continue
        want=Counter(s[f"want_{i}_{j}"] for j in range(3))
        given=Counter(s[f"served_{i}_{j}"] for j in range(3) if s[f"served_{i}_{j}"]>=0)
        left=want-given
        if left[fish] and sum(given.values())<3:
            options.append((i,left))
    return options

def slices(s):
    return [s[f"fillet_{j}"] for j in range(10)]

def available(s,f):
    if f in (3,4) and s["nori"]==0: return False
    tray=slices(s)
    return f in tray or (s[f"raw_{f}"]>0 and (f>=3 or -1 in tray))

def choose(s,held):
    counts=remaining_orders(s)
    ready=slices(s)
    eligible=[f for f in counts if counts[f]>0 and available(s,f)]
    if not eligible: return None
    def value(f):
        left=s[f"raw_{f}"]
        locked=f in held and left<=2
        return (2 if f in held and left>2 else 0 if locked else 1,
                sum(not any(p[k] for k in held) for _,p in open_plates(s,f)),
                f in ready, counts[f], -abs(s["tray_cursor"]-f))
    return max(eligible,key=value)

def steer(s,f,held):
    phase=s["phase"]
    tray=slices(s)
    if phase==2:
        if f in tray: return 4
        cur=s["tray_cursor"]
        return 5 if cur==f else (2 if f>cur else 3)
    if phase==3:
        return 5 if s["board_raw"]==f and f not in tray and s["board_raw_count"]>0 and -1 in tray else 6
    if phase==4:
        if f not in tray: return 6
        cur=s["fillet_cursor"]
        if tray[cur]==f: return 5
        goal=tray.index(f)
        if cur//5!=goal//5: return 2 if goal//5>cur//5 else 3
        return 4 if goal>cur else 1
    if phase==1:
        return 5 if s["board_piece"]==f or s["board_raw"]==f else 6
    if phase==0:
        actual=s["board_piece"]
        options=open_plates(s,actual)
        if not options: return 0
        def rank(item):
            i,missing=item
            return (int(not any(missing[k] for k in held)),sum(missing.values()) if actual in held else -sum(missing.values()),-abs(s["plate_cursor"]-i))
        dest=max(options,key=rank)[0]
        cur=s["plate_cursor"]
        return 5 if dest==cur else (2 if dest>cur else 3)
    return 0

def run(worker,config,seed,held):
    handoff=None
    target=None
    cuts=[]
    first_supply=None
    with KitchenEnv(worker,menu=config,period_ms=config["period_ms"],paired=True) as env:
        s,info=env.reset(seed)
        while True:
            wants=remaining_orders(s)
            if not handoff and s["phase"] in (2,4) and s["rice"]>0 and wants and all(f in held and not available(s,f) for f in wants):
                handoff=dict(time=s["time_ms"],rice=s["rice"],orders=dict(wants),raw=[s[f"raw_{f}"] for f in held],
                             refilling=[s[f"raw_refill_{f}"] for f in held],tray=slices(s),held=held)
            if handoff:
                action=info["guide"]
            else:
                if s["phase"]==6: target=None
                if target is None or (s["phase"]==2 and (not wants.get(target) or not available(s,target))):
                    target=choose(s,held)
                action=0 if target is None else steer(s,target,held)
            nxt,_,done,_,info=env.step(action)
            if handoff and first_supply is None:
                demand=remaining_orders(nxt)
                if any(available(nxt,f) for f in demand):
                    first_supply=nxt["time_ms"]
                elif s["rice"]>0:
                    before,after=Counter(slices(s)),Counter(slices(nxt))
                    for f in range(3):
                        if after[f]>before[f]: cuts.append(dict(time=nxt["time_ms"],fish=f,before=before[f],after=after[f]))
            s=nxt
            if done: break
        log=(env.out/"player.log").read_text(encoding="utf-8",errors="replace")
        marks=[int(l.split("|")[-1]) for l in log.splitlines() if l.startswith("SUSHI served ")]
        return dict(seed=seed,handoff=handoff,cuts=cuts,first_return_ms=first_supply,score=env.result["score"],
                    served=len(marks),wrong=sum(v<=0 for v in marks))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--start",type=int,default=19300)
    p.add_argument("--count",type=int,default=8)
    p.add_argument("--disabled",action="store_true")
    p.add_argument("--refined",action="store_true")
    args=p.parse_args()
    dev=read("refine" if args.refined else "train")
    name=dev["selected"]; case=list(dev["cases"][name])
    if args.disabled: case[1]=0
    worker=working_player()
    config=policy(dev["parent"],name,case)
    with ThreadPoolExecutor(2) as pool:
        rows=list(pool.map(lambda s:run(worker,config,s,(5,6)),range(args.start,args.start+args.count)))
    save(OUT/f"prep-stockout-{args.start}-{name}-{'off' if args.disabled else 'on'}.json",rows)
    print([(r["seed"],bool(r["handoff"]),len(r["cuts"]),r["wrong"]) for r in rows],flush=True)
