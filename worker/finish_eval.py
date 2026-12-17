"""Select refill and endgame scheduling parameters using whole, muted score attacks."""
import argparse
import json
import random
import statistics
from concurrent.futures import ThreadPoolExecutor
from experiment import ROOT, save
from inventory import play_model
from schedule_eval import model as scheduling_model
from watch import working_player

OUT = ROOT/"results"
# (refill strategy, endgame horizon in seconds, surplus-cut probability threshold)
CASES = {
    "previous": (0,0,0), "stage": (1,0,0), "finish": (0,20,0),
    "work_finish": (2,20,0), "forecast18": (2,20,1), "forecast055": (2,20,2),
    "forecast_long": (2,32,1), "forecast_short": (2,10,2),
    "two18": (3,20,1), "two055": (3,20,2), "lead18": (4,20,1), "lead055": (4,20,2),
    "lead_no_forecast": (4,20,0),
}
KEYS = ("score","incorrect","served","make_without_rice_s","staged_s","make_plus_staged_s",
        "cutting_during_refill_s","fillets_added_during_refill","terminal_fillets",
        "late_bonuses","late_points","late_serves","first_serve_after_refill_s")

def model(case):
    base=scheduling_model("one_both")
    work,window,forecast=case[:3]
    return dict(base,schedule=dict(base["schedule"],refill_work=work,finish_window=window,forecast=forecast,
                                   batch_limit=case[3] if len(case)>3 else 0))

def episode(worker,seed,name,case,visible):
    config=dict(model(case),variant=name)
    return play_model(worker,seed,config,visible=visible)

def evaluate(worker,cases,seeds,visible=False,workers=4):
    jobs=[(s,n,c) for s in seeds for n,c in cases.items()]
    with ThreadPoolExecutor(1 if visible else workers) as pool:
        rows=list(pool.map(lambda job:episode(worker,*job,visible),jobs))
    means={}
    for name in cases:
        group=[r for r in rows if r["variant"]==name]
        means[name]={k:statistics.mean(r[k] for r in group if r[k] is not None) for k in KEYS}
        for key in ("wet_visits","wet_single_visits","wet_batch_visits","repeat_after_single","wet_visit_pieces"):
            if key in group[0]: means[name][key]=statistics.mean(r[key] for r in group)
    return dict(cases=cases,seeds=seeds,means=means,runs=rows)

def selection(data,names,min_wait_gain=.5):
    # Learn on actual episode score. Eligibility requires progress on both requested behaviours.
    base=data["means"]["previous"]
    options=[n for n in names if data["means"][n]["incorrect"]==0 and
             data["means"][n]["make_without_rice_s"]<base["make_without_rice_s"] and
             (min_wait_gain is None or data["means"][n]["make_plus_staged_s"]<=base["make_plus_staged_s"]-min_wait_gain) and
             data["means"][n]["late_bonuses"]>=base["late_bonuses"] and data["means"][n]["score"]>=base["score"]]
    return max(options,key=lambda n:data["means"][n]["score"],default="previous")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["dev","refine","select","heldout","visible-base","visible","promote"])
    a=p.parse_args()
    if a.mode=="select":
        data=json.loads((OUT/"finish-refine.json").read_text())
        candidates=[n for n in data["cases"] if n!="previous"]
        data["selected"]=selection(data,candidates)
        data["forecast_candidate"]=selection(data,[n for n in candidates if CASES[n][2]>0])
        save(OUT/"finish-refine.json",data)
        print(data["selected"])
        raise SystemExit()
    if a.mode=="visible-base":
        data=evaluate(working_player(),{"previous":CASES["previous"]},[16300,16301],True)
    elif a.mode in ("dev","refine"):
        cases={n:CASES[n] for n in ("previous","stage","finish","work_finish","forecast18","forecast055","forecast_long","forecast_short")} if a.mode=="dev" else {n:CASES[n] for n in ("previous","forecast18","two18","two055","lead18","lead055","lead_no_forecast")}
        data=evaluate(working_player(),cases,list(range(16100,16105)))
        gain=None if a.mode=="dev" else .5
        data["selected"]=selection(data,[n for n in cases if n not in ("previous","stage","finish")],gain)
        data["forecast_candidate"]=selection(data,[n for n,c in cases.items() if c[2]>0],gain)
    else:
        dev=json.loads((OUT/"finish-refine.json").read_text())
        winner=dev["selected"]
        fc=dev["forecast_candidate"]
        if a.mode=="promote":
            for test in ("heldout","visible"):
                evidence=json.loads((OUT/f"finish-{test}.json").read_text())
                if evidence["selected"]!=winner or selection(evidence,[winner])!=winner or winner=="previous":
                    raise SystemExit("Candidate failed verification: "+test)
            save(OUT/"production-model.json",dict(model(CASES[winner]),variant=winner))
            print(winner)
            raise SystemExit()
        if a.mode=="visible":
            cases={winner:CASES[winner]}
            seeds=[16300,16301]
        else:
            cases={n:CASES[n] for n in ("previous",winner)}
            if fc!="previous":
                w,h,f=CASES[fc]
                cases.update({fc:CASES[fc],"matched_no_forecast":(w,h,0),"matched_uniform":(w,h,-f)})
                # Reuse an already scheduled experiment when its parameters are identical.
                cases={next(k for k,v in cases.items() if v==c):c for c in cases.values()}
            seeds=random.Random(16203).sample(range(200000,800000),16)
        data=evaluate(working_player(),cases,seeds,a.mode=="visible")
        if a.mode=="visible":
            baseline=json.loads((OUT/"finish-visible-base.json").read_text())
            assert baseline["seeds"]==seeds and winner!="previous"
            for key in ("means","cases"): data[key].update(baseline[key])
            data["runs"]=baseline["runs"]+data["runs"]
        data["selected"]=winner
    save(OUT/f"finish-{a.mode}.json",data)
    print(json.dumps({n:{k:round(v[k],2) for k in ("score","make_without_rice_s","make_plus_staged_s","late_bonuses","late_points")} for n,v in data["means"].items()}),flush=True)
