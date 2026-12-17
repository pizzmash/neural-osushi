"""Capture matched native scores and repeat the same policies with controlled startup timing."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
from planning_eval import pack, OUT
from strategy_experiment import game, selected_network, working_player

PAIR = "transfer-pairs"
REPEAT = "transfer-repeat"
MODELS = {"basic": selected_network(), "stock": OUT/"strategy-input-stock.csv"}
SEEDS = list(range(31000, 31032))


def run_group(worker, name, cases, workers=3, fast=True):
    manifest = OUT/(name+".json")
    previous = json.loads(manifest.read_text())["runs"] if manifest.exists() else []
    if previous and any(r.get("fast_profile",False)!=fast for r in previous):
        raise ValueError("Use a separate dataset for each Unity execution profile")
    done = {r["case_id"] for r in previous}
    def run(case):
        seed, policy, pad, rep = case
        key = f"{seed}-{policy}-{pad}-{rep}"
        settings = {"SUSHI_PARITY":"1", "SUSHI_EVENTS":"1"}
        if fast:
            settings.update(SUSHI_LEAN="1", SUSHI_FAST_START="1")
        if name.startswith("transfer-scene"):
            settings["SUSHI_SCENE_CLOCK"] = "1"
        if name == REPEAT or name.startswith("transfer-scene"):
            settings.update(SUSHI_MOTOR_PROBE="1", SUSHI_STARTUP_PAD=str(pad))
        row = game(worker, seed, MODELS[policy], settings=settings)
        return dict(row, case_id=key, policy=policy, pad=pad, rep=rep,
                    fast_profile=fast, network=MODELS[policy].name)
    pending = [c for c in cases if "-".join(map(str,c)) not in done]
    seeds = sorted({c[0] for c in cases})
    with ThreadPoolExecutor(workers) as pool:
        for row in pool.map(run,pending):
            previous.append(row)
            tmp = manifest.with_suffix(".pending")
            tmp.write_text(json.dumps(dict(test=seeds, runs=previous),indent=2)+"\n",encoding="utf8")
            tmp.replace(manifest)
            print(name,len(previous),row["case_id"],row["score"],flush=True)
    if not (OUT/(name+".npz")).exists() or pending:
        pack(name)
    if name == REPEAT or name.startswith("transfer-scene"):
        motors = {}
        for row in previous:
            lines=(OUT.parent/row["path"]/"player.log").read_text(encoding="utf8").splitlines()
            origin = None
            states, keys, clocks = [], [], []
            for line in lines:
                if line.startswith("SUSHI motor "):
                    _,f,edge,state,t,ft = line[12:].split("|")
                    if origin is None: origin=int(f)
                    states.append((int(f)-origin+1,["input","after","late"].index(edge),int(state),
                                   round(float(t)*1e6),round(float(ft)*1e6),int(f)))
                if line.startswith("SUSHI scene "):
                    clocks.append(float(line[12:]))
                if line.startswith("SUSHI parity "):
                    keys.append(("WAIT","UP","RIGHT","LEFT","DOWN","Z","X").index(line[13:].split("|",1)[0]))
            motors[row["case_id"]]=np.array(states,dtype=np.int32)
            motors[row["case_id"]+"_keys"]=np.array(keys,dtype=np.int8)
            if clocks:
                assert len(clocks)==len(keys)
                motors[row["case_id"]+"_clocks"]=np.array(clocks,dtype=np.float32)
        np.savez_compressed(OUT/(name+"-motor.npz"),**motors)


if __name__=="__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene",action="store_true")
    parser.add_argument("--scene-holdout",action="store_true")
    parser.add_argument("--extend",action="store_true")
    parser.add_argument("--scene-repeat",action="store_true")
    parser.add_argument("--fast-check",action="store_true")
    args = parser.parse_args()
    worker=working_player()
    if args.fast_check:
        cases=[(31200,"basic",0,0),(31201,"stock",0,0),(31207,"basic",0,0)]
        run_group(worker,"transfer-scene-fast",cases,workers=3)
        raise SystemExit
    # Reproduce published reference cohorts with their original instrumentation settings.
    if args.scene_repeat:
        run_group(worker,"transfer-scene-repeat",[(s,p,0,i) for i in range(4)
                  for s,p in [(30240,"stock"),(31000,"basic")]],workers=2,fast=False)
        raise SystemExit
    if args.extend:
        MODELS["candidate"]=OUT/"transfer-candidate.csv"
        # A fixed second block. Rotate execution order to share machine conditions.
        names=list(MODELS)
        cases=[(s,names[(s+i)%3],0,0) for s in range(31300,31332) for i in range(3)]
        run_group(worker,"transfer-extension",cases,workers=4,fast=False)
        raise SystemExit
    if args.scene_holdout:
        run_group(worker,"transfer-scene-holdout",[(s,p,0,0) for s in range(31200,31208)
                  for p in MODELS],workers=3,fast=False)
        raise SystemExit
    if args.scene:
        run_group(worker,"transfer-scene",[(s,p,pad,0) for pad in (0,1,180)
                  for s,p in [(30240,"stock"),(31000,"basic")]],workers=1,fast=False)
        raise SystemExit
    # Interleave repetitions before looking at scores. Each case starts a fresh process.
    repeats=[(s,p,pad,i) for i in range(3) for pad in ([0,1,180] if i%2==0 else [180,1,0])
             for s,p in [(30240,"stock"),(31000,"basic")]]
    run_group(worker, REPEAT, repeats, fast=False)
    run_group(worker, PAIR, [(s,p,0,0) for s in SEEDS for p in
                             (("basic","stock") if s%2==0 else ("stock","basic"))], fast=False)
