"""Paired experiments for prep during rice refill, last-piece use and input latency."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse
import json
import statistics
from menu_learn import trial, OUT
from experiment import ROOT,save

# The first four settings form a 2x2 comparison at identical input cadence.
CASES=[
    ("baseline",35,[0,0,0,0]), ("finish",35,[0,0,0,1]),
    ("rice",35,[0,1.7,2,0]), ("rice_finish",35,[0,1.7,2,1]),
    ("fast",17,[0,0,0,0]), ("fast_rice_finish",17,[0,1.7,2,1]),
    ("fast_finish",17,[0,0,0,1]), ("fast_rice",17,[0,1.7,2,0])]
METRICS=("rice_refill_s","make_without_rice_s","cutting_during_refill_s","fillets_added_during_refill",
         "raw_restock_lock_s","last_piece_cut_requests","terminal_fillets")

def long_cutting_visits(log):
    visits=[]
    for line in log.splitlines():
        if line.startswith("SUSHI long-visit "):
            time,fish,cut,rice,ordered=line.removeprefix("SUSHI long-visit ").split("|")
            visits.append(dict(remaining_s=float(time),fish=int(fish),cut=int(cut),rice=int(rice),ordered=int(ordered)))
    return visits

def play_model(worker,seed,model,visible=False,paired=False,trace=False,*,audio=False):
    r=trial(worker,seed,model["weights"],True,model["period_ms"],visible,paired,trace,model["stocks"],model.get("reserve_slots",2),model.get("schedule"),audio=audio)
    log=(ROOT/r["path"]/"player.log").read_text(errors="replace",encoding="utf-8")
    event=next(x for x in log.splitlines() if x.startswith("SUSHI inventory "))
    vals=list(map(float,event.removeprefix("SUSHI inventory ").split("|")))
    if len(vals)!=len(METRICS): raise ValueError("Unexpected inventory schema")
    r.update(dict(zip(METRICS,vals)),variant=model["variant"])
    timing=next((s for s in log.splitlines() if s.startswith("SUSHI scheduling ")),None)
    if timing:
        wait,wet,shortcuts,interior,nori,raw=timing.removeprefix("SUSHI scheduling ").split("|")
        r.update(nori_wait_s=float(wait),cuts_outside_refill=int(wet),tray_shortcuts=int(shortcuts),
                 interior_shortcuts=int(interior),other_serves_during_nori=int(nori),
                 other_serves_during_raw=list(map(int,raw.split(","))))
    endgame=next((s for s in log.splitlines() if s.startswith("SUSHI endgame ")),None)
    if endgame:
        staged,bonuses,points,serves,total,count=map(float,endgame.removeprefix("SUSHI endgame ").split("|"))
        r.update(staged_s=staged,make_plus_staged_s=staged+r["make_without_rice_s"],late_bonuses=int(bonuses),
                 late_points=int(points),late_serves=int(serves),first_serve_after_refill_s=total/count if count else None)
    batch=next((s for s in log.splitlines() if s.startswith("SUSHI batches ")),None)
    if batch:
        keys=("wet_visits","wet_single_visits","wet_batch_visits","repeat_after_single","wet_visit_pieces")
        values=list(map(int,batch.removeprefix("SUSHI batches ").split("|")))
        if len(values)!=len(keys): raise ValueError("Unexpected cutting visit metrics")
        r.update(zip(keys,values))
    prep=next((s for s in log.splitlines() if s.startswith("SUSHI prep ")),None)
    if prep:
        long_visits,longest,windows,seconds,cuts,idle=prep.removeprefix("SUSHI prep ").split("|")
        r.update(long_visits=int(long_visits),long_visit_details=long_cutting_visits(log),longest_visit=int(longest),shortage_windows=int(windows),
                 shortage_seconds=float(seconds),shortage_cuts=int(cuts),shortage_wait_s=float(idle))
    return r

def selected(worker,seed,visible=False,paired=False,trace=False,*,audio=False):
    model=json.loads((OUT/"production-model.json").read_text())
    return play_model(worker,seed,model,visible,paired,trace,audio=audio)

def development(worker):
    # Freeze a learned parent before the inventory comparison. No held-out score enters training.
    parent=json.loads((OUT/"menu-training.json").read_text())["curve"][1]["champion"]
    models=[dict(weights=parent,period_ms=period,stocks=stocks,variant=name,reserve_slots=0) for name,period,stocks in CASES]
    seeds=list(range(7350,7356))
    with ThreadPoolExecutor(4) as pool:
        jobs=[(seed,m) for seed in seeds for m in models]
        runs=list(pool.map(lambda job:play_model(worker,*job),jobs))
    means={}
    for model in models:
        group=[r for r in runs if r["variant"]==model["variant"]]
        means[model["variant"]]={key:statistics.mean(r[key] for r in group) for key in ("score","incorrect",*METRICS)}
    winner=max(models,key=lambda m:means[m["variant"]]["score"]-200*means[m["variant"]]["incorrect"])
    save(OUT/"inventory-development.json",dict(seeds=seeds,means=means,runs=runs,selection=winner["variant"]))
    save(OUT/"production-model.json",dict(winner,reserve_slots=2,parent_generation=2,training="cross-entropy",strict=True))
    print(winner["variant"],{k:v["score"] for k,v in means.items()},flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["dev","evaluate","visible-control"])
    p.add_argument("worker",type=Path)
    a=p.parse_args()
    if a.mode=="dev": development(a.worker)
    elif a.mode=="evaluate":
        with ThreadPoolExecutor(4) as pool:
            runs=list(pool.map(lambda seed:selected(a.worker,seed),range(9400,9416)))
        save(OUT/"production-held-out.json",runs)
        print([r["score"] for r in runs],flush=True)
    else:
        parent=json.loads((OUT/"menu-training.json").read_text())["curve"][1]["champion"]
        r=play_model(a.worker,9280,dict(weights=parent,period_ms=35,stocks=[0,0,0,0],variant="control"),True,trace=True)
        save(OUT/"inventory-visible-control.json",r)
        print(r["score"],r["incorrect"],flush=True)
