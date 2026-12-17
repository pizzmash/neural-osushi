"""Restartable experiment stages. Each dependent job starts only after its input is complete."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/"results"/os.environ.get("SUSHI_SEARCH_RUN","search-v1")
BASE=ROOT/"results/token-policy-v1/raw-observation-scale/best.pt"
DEV,CONFIRM=7300000,7400000
DEADLINE=float(os.environ.get("SUSHI_SEARCH_DEADLINE_EPOCH","inf"))
def read(path):
    return json.loads(path.read_text())
def save(name,obj):
    file=RUN/(name+".json");file.parent.mkdir(parents=True,exist_ok=True)
    tmp=file.with_suffix(".tmp");tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n");tmp.replace(file)
def execute(script,args):
    seconds=DEADLINE-time.time()
    if seconds<=0:raise TimeoutError("Search study deadline")
    subprocess.run([sys.executable,"-u",str(ROOT/"worker"/script),*map(str,args)],cwd=ROOT,check=True,
                   timeout=None if seconds==float("inf") else seconds)
def eval_policy(model,label,seed=CONFIRM,count=1024):
    base="confirm/base" if seed==CONFIRM else "dev/base"
    file=RUN/(label+".json")
    if file.exists():
        result=read(file)
        if result["config"]["sha256"]!=sha(model):raise ValueError("Evaluation checkpoint changed")
        if result["summary"]["n"]==count:return result
    execute("search_eval.py",["policy",label,"--model",model,"--seed",seed,"--count",count,"--reference",base,"--batch",128])
    return read(file)
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def fit(name,shards,parent,kind,lr,anchor,epochs=16,value_weight=.15):
    file=RUN/name/"curve.json"
    if not file.exists() or read(file)['curve'][-1]['epoch']!=epochs:
        execute("search_distill.py",[name,*shards,"--model",parent,"--kind",kind,"--lr",lr,"--anchor",anchor,
                         "--epochs",epochs,"--value-weight",value_weight,"--dev",512])
    return RUN/name/"best.pt"
def rank(name,entries):
    full=[]
    for model,label in entries:
        data=read(RUN/(label+".json"));s=data["summary"]
        full.append(dict(model=str(model.relative_to(ROOT)),sha256=sha(model),evaluation=label,**s,
                         paired=data.get("paired",dict(mean=0,ci95=[0,0]))))
    eligible=[r for r in full if r["avg"]["wrong"]==0 and r["tray_stall_rate"]<=.01]
    winner=max(eligible,key=lambda r:r["mean"])
    save(name,dict(candidates=full,winner=winner,criterion="Highest paired confirmation mean with zero wrong deliveries and <=1% full-tray stalls"))
    print(name,winner["model"],winner["paired"],flush=True)
    return ROOT/winner["model"]
def best(phase):
    return ROOT/read(RUN/(phase+"-selection.json"))["winner"]["model"]
def round2():
    parent=RUN/"round1-pair/best.pt"
    rows=[(BASE,"confirm/base"),(parent,"confirm/pair1"),(RUN/"round1-soft/best.pt","confirm/soft1")]
    for name,kind,lr,anchor,shards in [
        ("round2-imitate","imitate",.00013,.45,["round2:54"]),
        ("round2-pair","pair",.000065,2,["round1:36","round2:54"]),
        ("round2-soft","soft",.00009,1.2,["round1:36","round2:54"])]:
        model=fit(name,shards,parent,kind,lr,anchor)
        label="confirm/"+name;eval_policy(model,label);rows.append((model,label))
    rank("round2-selection",rows)
def trajectories(name,parent,seed,shards,workers,slots=40,draws=6,horizon=16,racing=False):
    def lane(i):
        execute("search_trajectories.py",[name,"--model",parent,"--seed",seed,"--shards",shards,
                         "--stride",workers,"--offset",i,"--count",32,"--slots",slots,"--draws",draws,"--horizon",horizon,
                         *(['--screen-width',7,'--screen-draws',4,'--screen-horizon',8,'--width',3] if racing else [])])
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lane,range(workers)))
def deepen(name,parent,shards,extra):
    current=read(RUN/(extra+"-selection.json"))
    rows=[(BASE,"confirm/base"),(parent,current["winner"]["evaluation"])]
    for suffix,kind,lr,anchor,epochs,critic in [
        ("mirror","mirror",.000075,.3,12,.04),
        ("imitation","imitate",.00012,.3,16,.15),
        ("soft","soft",.00011,.6,12,.15),
        ("ranking","ranking",.000085,1.,16,.12),
        ("pair","pair",.000055,2.,12,.10)]:
        label=name+"-"+suffix
        model=fit(label,shards,parent,kind,lr,anchor,epochs,critic)
        path="confirm/"+label;eval_policy(model,path);rows.append((model,path))
    rank(name+"-selection",rows)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("stage",choices=("round2","trajectory3","fit3","trajectory4","fit4"))
    p.add_argument("--workers",type=int,default=2);a=p.parse_args()
    if a.stage=="round2":round2()
    if a.stage=="trajectory3":trajectories("trajectory3",best("round2"),6600000,48,a.workers)
    if a.stage=="fit3":deepen("round3",best("round2"),["trajectory3:48"],"round2")
    if a.stage=="trajectory4":trajectories("trajectory4",best("round3"),6700000,32,a.workers,70,12,32,True)
    if a.stage=="fit4":deepen("round4",best("round3"),["trajectory3:48","trajectory4:32"],"round3")
