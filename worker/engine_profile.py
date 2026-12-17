"""Measure end-to-end throughput separately from frame/state parity tests."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import statistics as st
from time import perf_counter
from strategy_experiment import ROOT,OUT,game,working_player,selected_network,save

def run(worker,seed,mode,more=None):
    settings={"SUSHI_PROFILE":"1"}
    if mode in ("lean","fast"): settings["SUSHI_LEAN"]="1"
    if mode=="fast": settings["SUSHI_FAST_START"]="1"
    settings.update(more or {})
    return game(worker,seed,selected_network(),settings=settings)

def phases(worker):
    blocks=[]
    for i in range(3):
        for mode in (("ordinary","lean","fast"),("fast","ordinary","lean"),("lean","fast","ordinary"))[i]:
            row=run(worker,29211+i,mode)
            blocks.append(dict(row,mode=mode))
            save(OUT/"engine-phases.json",blocks)
    for mode in ("ordinary","lean","fast"):
        g=[r for r in blocks if r["mode"]==mode]
        print(mode,st.mean(r["seconds"] for r in g),{k:round(st.mean(r["timings_s"][k] for r in g),3) for k in g[0]["timings_s"]},flush=True)

def scaling(worker):
    result={}
    for n in (1,2,4,6):
        start=perf_counter()
        with ThreadPoolExecutor(n) as pool:
            rows=list(pool.map(lambda seed:run(worker,seed,"fast"),range(29241,29247)))
        elapsed=perf_counter()-start
        result[n]=dict(wall_s=elapsed,games_per_minute=60*len(rows)/elapsed,
                       cpu_cores=sum(r["cpu_seconds"] for r in rows)/elapsed,runs=rows)
        print("parallel",n,result[n]["games_per_minute"],flush=True)
        save(OUT/"engine-scaling.json",result)

def frames(row):
    lines=(ROOT/row["path"]/"player.log").read_text(encoding="utf-8",errors="replace").splitlines()
    return [s.removeprefix("SUSHI parity ").split("|") for s in lines if s.startswith("SUSHI parity ")]
def compare(a,b):
    if len(a)!=len(b): raise ValueError("Unmatched frame counts")
    action=sum(x[0]!=y[0] for x,y in zip(a,b)); state=sum(x[1]!=y[1] for x,y in zip(a,b))
    changed={}
    for x,y in zip(a,b):
        if x[1]!=y[1]:
            for i,(v,w) in enumerate(zip(x[1].split(","),y[1].split(","))):
                if v!=w: changed[i]=changed.get(i,0)+1
    return dict(frames=len(a),fields=len(a[0][1].split(",")),action_differences=action,state_differences=state,by_field=changed)
def parity(worker):
    groups=[]
    for seed in (29271,29272,29273):
        config={"SUSHI_PARITY":"1"}
        base=run(worker,seed,"ordinary",config)
        source=frames(base)
        tape=ROOT/"captures"/f"speed-tape-{seed}.txt"
        tape.write_text("".join(a+"\n" for a,_ in source),encoding="ascii")
        replay=dict(config,SUSHI_TAPE=str(tape))
        jobs=[("ordinary",replay),("fast",replay),("fast",config)]
        with ThreadPoolExecutor(3) as pool:
            repeat,test,autonomous=pool.map(lambda job:run(worker,seed,*job),jobs)
        group=dict(seed=seed,runs=[base,repeat,test,autonomous],tape_sha256=hashlib.sha256(tape.read_bytes()).hexdigest(),
                   control_repeat=compare(source,frames(repeat)),fixed_tape=compare(frames(repeat),frames(test)),
                   autonomous=compare(source,frames(autonomous)))
        groups.append(group)
        save(OUT/"engine-parity.json",groups)
        print("parity",seed,group["fixed_tape"]["state_differences"],[r["score"] for r in group["runs"]],flush=True)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["phases","scaling","parity"])
    mode=parser.parse_args().mode
    {"phases":phases,"scaling":scaling,"parity":parity}[mode](working_player())
