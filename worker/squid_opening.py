"""Compare legal three- and five-slice openings on the score attack seen in the window."""
import argparse
from kitchen_env import KitchenEnv
from scheduling_probe import remaining_orders
from prep_search import OUT, read, policy, working_player, save, PARENT
from finish_eval import model

def branch(worker,config,target,seed):
    visits=[]
    start=None
    initial=None
    first_empty=None
    with KitchenEnv(worker,menu=config,period_ms=config["period_ms"],paired=True) as env:
        state,info=env.reset(seed)
        while True:
            s=state
            ready=sum(s[f"fillet_{j}"]==2 for j in range(10))
            if initial is None:
                initial={k:v for k,v in s.items() if k.startswith(("want_","open_","raw_","fillet_")) or k=="rice"}
            if first_empty is None and s["rice"]==0: first_empty=s["time_ms"]
            board=s["phase"]==3 and s["board_raw"]==2
            if board and start is None:
                start=dict(time=s["time_ms"],ready=ready,ordered=remaining_orders(s)[2],rice=s["rice"],raw=s["board_raw_count"])
            if start and s["phase"]!=3:
                visits.append(dict(**start,end_ms=s["time_ms"],added=ready-start["ready"]))
                start=None
            action=info["guide"]
            if target and not visits and board:
                if ready<target and s["board_raw_count"]>0: action=5
                elif ready>=target: action=6
            state,_,end,_,info=env.step(action)
            if end: break
        events=[]
        for line in (env.out/"player.log").read_text(encoding="utf-8",errors="replace").splitlines():
            if line.startswith("SUSHI served "):
                time,plate,slot,fish,mark=line[13:].split("|")
                events.append((float(time),int(plate),int(slot),int(fish),int(mark)))
        wrong=sum(e[-1]<=0 for e in events)
        if target and (not visits or visits[0]["added"]!=target): raise ValueError("Opening was not executed")
        return dict(target=target,initial=initial,first_empty_ms=first_empty,visits_before_first_refill=[
            v for v in visits if first_empty is None or v["time"]>=first_empty],first_serves=events[:12],
            score=env.result["score"],served=len(events),incorrect=wrong)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--auto",action="store_true")
    a=p.parse_args()
    worker=working_player()
    seed=19220
    if a.auto:
        dev=read("refine")
        name=dev["selected"]
        sample=branch(worker,policy(dev["parent"],name,dev["cases"][name]),0,seed)
        save(OUT/"prep-squid-auto.json",sample)
        print(sample["visits_before_first_refill"],sample["score"])
    else:
        config=policy(model((4,20,1,3)),"incumbent",PARENT)
        rows=[branch(worker,config,n,seed) for n in (3,5)]
        save(OUT/"prep-squid-opening.json",dict(seed=seed,matching_initial=rows[0]["initial"]==rows[1]["initial"],runs=rows))
        print([(r["visits_before_first_refill"],r["score"]) for r in rows])
