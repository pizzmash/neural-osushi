"""Calibrate motor timings and evaluate deterministic planning rules against licensed reference traces."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path, PureWindowsPath
import statistics as st
import time

os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
from planning_env import OUT,CAP,PlanningEnv,batch_play,probabilities

ROOT=OUT.parent
# Match KitchenLink.Observe on a clean checkout without first recording a schema.
NAMES = ("time_ms score phase tray_cursor fillet_cursor plate_cursor busy hold_z "
         "rice rice_refill nori nori_refill raw_refilling board_raw board_raw_count "
         "board_piece board_moving board_making").split()
NAMES.extend(f"{key}_{fish}" for fish in range(7) for key in ("raw", "raw_refill"))
NAMES.extend(f"fillet_{slot}" for slot in range(10))
for plate in range(4):
    NAMES.append(f"open_{plate}")
    NAMES.extend(f"{key}_{plate}_{slot}" for slot in range(3)
                 for key in ("want", "style", "served", "served_style"))
schema = OUT / "kitchen-schema.json"
if schema.is_file() and json.loads(schema.read_text())["fields"] != NAMES:
    raise ValueError("The local kitchen schema differs from KitchenLink.Observe")
INDEX={k:i for i,k in enumerate(NAMES)}
MODES=("first","cut","leave","board_serve","direct","slice")
FALLBACK={"first":1.4,"cut":.76,"leave":.4,"board_serve":2.0,"direct":1.9,"slice":1.7}
def write(name,data):
    (OUT/name).write_text(json.dumps(data,indent=2,allow_nan=False)+"\n",encoding="utf-8")

PROBE_EVENTS = ("origin", "before_orders", "after_orders", "late_orders", "end_orders",
                "before_score", "after_score", "late_score", "end_score", "evaluated",
                "credit_call", "decision", "last_input", "end", "hold", "release")

def pack_openings():
    """Keep one copy of the native opening per seed, including repeated trials."""
    openings = {}
    counts = defaultdict(int)
    for log in (ROOT / "captures/cadence").glob("*/player.log"):
        seed = None
        with log.open(encoding="utf-8", errors="replace") as lines:
            for line in lines:
                if line.startswith("SUSHI start seed="):
                    seed = int(line.split("=", 1)[1])
                    continue
                if seed is not None and line.startswith(("SUSHI event ", "SUSHI parity ")):
                    index = 2 if line.startswith("SUSHI event ") else 1
                    row = np.fromstring(line.split("|", 3)[index], sep=",", dtype=np.int32)
                    # Only the first observation, before any delivery.
                    if len(row) < len(NAMES) or row[1] or any(given(row)):
                        break
                    order = tickets(row)
                elif seed is not None and line.startswith("SUSHI trace 0,"):
                    order = [tuple(map(int, t.split("."))) for t in line.split(",")[6].split("/")]
                elif line.startswith(("SUSHI result ", "SUSHI served ")):
                    break
                else:
                    continue
                if len(order) != 4 or not all(t and len(t) == 3 for t in order):
                    raise ValueError(f"Incomplete opening in {log}")
                if openings.setdefault(seed, order) != order:
                    raise ValueError(f"Inconsistent openings for seed {seed} in {log}")
                counts[seed] += 1
                break
    if not openings:
        raise ValueError("No native openings found")
    seeds = sorted(openings)
    np.savez_compressed(OUT / "native-seed-openings.npz", seeds=np.array(seeds, dtype=np.int32),
                        orders=np.array([openings[s] for s in seeds], dtype=np.uint8),
                        counts=np.array([counts[s] for s in seeds], dtype=np.int32))
    print(len(seeds), "distinct seeds from", sum(counts.values()), "games")


def pack(name="planning-reference"):
    manifest=json.loads((OUT/(name+".json")).read_text())
    arrays={}
    for run in manifest["runs"]:
        prefix=str(run.get("case_id",run["seed"]))+"_"; obs=[]; acts=[]; frames=[]; masks=[]; draws=[]; tail=[]; probes=[]
        terminal = scene_origin = None
        rng_states = []
        log = ROOT / PureWindowsPath(run["path"]) / "player.log"
        for line in log.read_text(encoding="utf-8",errors="replace").splitlines():
            if line.startswith("SUSHI scene-start "):
                scene_origin = int(line.removeprefix("SUSHI scene-start "))
            elif scene_origin is None and line.startswith("SUSHI scene "):
                scene_origin = round(float(line[12:])*60)
            elif line.startswith("SUSHI rng "):
                frame, words = line.removeprefix("SUSHI rng ").split("|")
                rng_states.append((int(frame), *map(int, words.split(","))))
            elif line.startswith("SUSHI tick "):
                frame, seq, event, value, remaining = line[11:].split("|")
                probes.append((int(frame), int(seq), PROBE_EVENTS.index(event), int(value), round(float(remaining)*1e6)))
            elif line.startswith("SUSHI parity "):
                frames.append(np.fromstring(line.split("|",1)[1],sep=",",dtype=np.int32))
            elif line.startswith("SUSHI action-tail "):
                tail=list(map(float,line.removeprefix("SUSHI action-tail ").split(",")))
            elif line.startswith("SUSHI action-draw "):
                draws.append(float(line.removeprefix("SUSHI action-draw ")))
            elif line.startswith("SUSHI event "):
                action,ids,state,_=line[12:].split("|")
                obs.append(np.fromstring(state,sep=",",dtype=np.int32)); acts.append(int(action))
                masks.append(sum(1<<int(k) for k in ids.split(",")))
            elif line.startswith("SUSHI terminal "):
                terminal=np.fromstring(line.removeprefix("SUSHI terminal "),sep=",",dtype=np.int32)
        if len(frames) <= 10000 or terminal is None or terminal[1] != run["score"] or len(acts) != len(obs):
            raise ValueError(f"Incomplete Unity capture in {log}")
        if scene_origin is not None:
            arrays[prefix+"scene_start_frame"] = np.int32(scene_origin)
        if rng_states:
            arrays[prefix+"rng_states"] = np.asarray(rng_states, dtype=np.uint32)
        if probes:
            assert [p[1] for p in probes] == list(range(len(probes)))
            arrays[prefix+"probe"] = np.array(probes, dtype=np.int32)
        if draws:
            assert len(draws) == len(acts)
            arrays[prefix+"draws"] = np.array(draws + tail)
        for key,v in dict(obs=obs,acts=acts,frames=frames,masks=np.array(masks,dtype=np.uint64),terminal=terminal).items():
            arrays[prefix+key]=np.array(v)
    np.savez_compressed(OUT/(name+".npz"),**arrays)

def raw(x):
    a=[int(x[INDEX[f"raw_{f}"]]) for f in range(7)]
    board=int(x[13])
    if board>=0: a[board]=max(a[board],int(x[14]))
    return a+[int(x[8]),int(x[10])]

def tickets(x):
    return [tuple(int(x[INDEX[f"want_{p}_{j}"]]) for j in range(3)) if x[INDEX[f"open_{p}"]] else None for p in range(4)]

def given(x):
    return [[int(x[INDEX[f"served_{p}_{j}"]]) for j in range(3) if x[INDEX[f"served_{p}_{j}"]]>=0] for p in range(4)]

def orders(frames):
    queues=[[] for _ in range(4)]
    for p in range(4):
        open_=frames[:,INDEX[f"open_{p}"]]
        for j in np.flatnonzero(np.diff(open_)==1)+1: queues[p].append(tickets(frames[j])[p])
    return tickets(frames[0]),queues

def data(archive,seed):
    result = {k:archive[f"{seed}_{k}"] for k in ("frames","obs","acts","masks","terminal")}
    if f"{seed}_scene_start_frame" in archive:
        result["scene_start_frame"] = int(archive[f"{seed}_scene_start_frame"])
    return result

def kind(a,x,prior):
    if a==31: return "wait",-1,-1
    if a>=32:
        f=int(x[13]); p=prior%4 if prior is not None and prior<28 else -1
        return ("cut" if a==33 else "board_serve" if p>=0 else "leave"),f,p
    f=a//4 if a<28 else a-28; p=a%4 if a<28 else -1
    return ("first" if a>=28 or (f<3 and f not in x[32:42]) else "slice" if f<3 else "direct"),f,p

def motor_features(x,f,p):
    indices=np.flatnonzero(x[32:42]==f)
    i=int(indices[0]) if len(indices) else -1; cur=int(x[4])
    distance=abs(i//5-cur//5)+abs(i%5-cur%5) if i>=0 else 0
    return [1,abs(int(x[3])-f),abs(int(x[5])-p) if p>=0 else 0,distance,int(x[13]==f)]

def calibrate(datasets):
    delays=[[] for _ in CAP]; off=[]; close=[]; credit=[]; bonuses=[]; examples=defaultdict(list)
    after_take=defaultdict(list); post_delivery=defaultdict(list)
    for g in datasets:
        frame=g["frames"]; elapsed=(180000-frame[:,0])/1000.
        quantities=np.array([raw(x) for x in frame])
        for f in range(9):
            q=quantities[:,f]
            onset=np.flatnonzero((q[:-1]>0)&(q[1:]==0))+1
            ends=np.flatnonzero((q[:-1]==0)&(q[1:]==CAP[f]))+1
            for k in onset:
                after=ends[ends>k]
                if len(after) and 4<elapsed[after[0]]-elapsed[k]<30: delays[f].append(elapsed[after[0]]-elapsed[k])
        scores=np.diff(frame[:,1],prepend=0)
        plus=elapsed[scores==70]; bonus=elapsed[scores==100]
        for t in bonus:
            prev=plus[plus<=t]
            if len(prev) and t-prev[-1]<1: bonuses.append(t-prev[-1])
        for p in range(4):
            op=frame[:,INDEX[f"open_{p}"]]
            opened=elapsed[np.flatnonzero(np.diff(op)==1)+1]; closed=elapsed[np.flatnonzero(np.diff(op)==-1)+1]
            for t in closed:
                later=opened[opened>t]
                if len(later): off.append(later[0]-t)
            for j in range(3):
                val=frame[:,INDEX[f"served_{p}_{j}"]]
                for k in np.flatnonzero((val[:-1]<0)&(val[1:]>=0))+1:
                    t=elapsed[k]; later=plus[plus>=t]
                    if len(later) and later[0]-t<1.2: credit.append(later[0]-t)
                    if j==2:
                        later=closed[closed>=t]
                        if len(later) and later[0]-t<3: close.append(later[0]-t)
        prior=None
        for i,(x,y) in enumerate(zip(g["obs"],g["obs"][1:])):
            a=int(g["acts"][i]); mode,f,p=kind(a,x,prior)
            if a<31: prior=a
            dt=(x[0]-y[0])/1000.
            if p>=0 and mode in ("direct","slice","board_serve"):
                piece=frame[(frame[:,0]<=x[0])&(frame[:,0]>=y[0])]
                take=np.flatnonzero(np.diff(piece[:,8])==-1)+1
                if len(take)==1: after_take[mode].append((piece[take[0],0]-y[0])/1000.)
                for slot in range(3):
                    v=piece[:,INDEX[f"served_{p}_{slot}"]]
                    placed=np.flatnonzero((v[:-1]<0)&(v[1:]>=0))+1
                    if len(placed)==1: post_delivery[mode].append((piece[placed[0],0]-y[0])/1000.)
            if f<0 or dt<=0 or dt>4.5: continue
            if mode in ("first","cut") and y[2]!=3: continue
            if mode in ("direct","slice","board_serve") and (not x[8] or (f in (3,4) and not x[10])): continue
            examples[mode].append((motor_features(x,f,p),dt))
    timings={}
    for mode in MODES:
        xy=examples[mode]
        prior=np.array([FALLBACK[mode],0.,0.,0.,0.])
        if xy:
            x=np.array([a for a,_ in xy]); y=np.array([b for _,b in xy])
            prior=np.linalg.solve(x.T@x+3*np.eye(5),x.T@y+3*prior)
        timings[mode]=prior.tolist()
    return dict(after_take={k:st.median(v) for k,v in after_take.items()},post_delivery={k:st.median(v) for k,v in post_delivery.items()},
                refill=[float(np.median(v)) if v else (8 if f==7 else 10 if f==8 else 15) for f,v in enumerate(delays)],
                refill_samples=list(map(len,delays)),timing=timings,timing_samples={k:len(examples[k]) for k in MODES},
                credit_delay=float(np.median(credit)),bonus_delay=float(np.median(bonuses)),
                close_delay=float(np.median(close)),order_delay=float(np.median(off)))

def compare_state(env,x):
    actual=raw(x)
    a=[env.stock[i]==actual[i] for i in range(9)]
    tray=x[32:42].tolist()
    plate_match=[env.orders[p]==t for p,t in enumerate(tickets(x))]
    servings=[env.given[p]==v for p,v in enumerate(given(x))]
    return dict(inventory=all(a),rice=a[7],nori=a[8],raw=all(a[:7]),
                fillet_counts=all(env.fillets.count(f)==tray.count(f) for f in range(3)),orders=all(plate_match),
                served=all(servings),score=env.points==x[1],time_error_s=abs(env.now-(180000-x[0])/1000.))

def independent_rules(params):
    initial=[(2,2,0),(5,0,1),(3,6,1),(4,6,5)]
    e=PlanningEnv(params); e.reset(7,initial)
    for _ in range(5): e.cut(2)
    assert e.stock[2]==0 and e.fillets.count(2)==5 and e.due[2] is not None
    try: e.cut(2)
    except ValueError: pass
    else: raise AssertionError("Cut from empty block")
    e.make(2); e.deliver(0); e.make(2); e.deliver(0); e.cut(0); e.make(0); e.deliver(0)
    assert e.stock[7]==11 and e.fillets.count(2)==3
    e.advance(max(1.5,params["credit_delay"]+params["bonus_delay"]+.1)); assert e.points==310
    e.advance(params["refill"][2]); assert e.stock[2]==5 and e.orders[0] is not None
    e.make(3); assert e.stock[8]==5 and e.stock[3]==7
    e.deliver(2)
    snapshot=e.clone()
    a=e.actions()[0]; forward=e.step(a); e.restore(snapshot)
    assert e.step(a)==forward
    return True

def accounting(g,params):
    """Compare whole-episode conservation and credits independently of macro timing."""
    frames=g["frames"]
    elapsed=(180000-frames[:,0])/1000
    quantities=np.array([raw(v) for v in frames])
    usage=[]
    for f in range(9):
        q=quantities[:,f]
        empty=np.flatnonzero((q[:-1]>0)&(q[1:]==0))+1
        reloaded=np.flatnonzero((q[:-1]==0)&(q[1:]==CAP[f]))+1
        reloads=sum(any(elapsed[e]+4<elapsed[k] and not np.any(q[e:k]) for e in empty) for k in reloaded)
        usage.append(int(q[0]-q[-1]+CAP[f]*reloads))
    added=[]; removed=[]
    for f in range(3):
        delta=np.diff((frames[:,32:42]==f).sum(axis=1))
        added.append(int(delta[delta>0].sum())); removed.append(int(-delta[delta<0].sum()))
    predicted=0; pieces=[0]*7; complete=0
    for plate in range(4):
        for slot in range(3):
            v=frames[:,INDEX[f"served_{plate}_{slot}"]]
            for k in np.flatnonzero((v[:-1]<0)&(v[1:]>=0))+1:
                f=int(v[k]); pieces[f]+=1
                ticket=tickets(frames[k])[plate]; placed=given(frames[k])[plate]
                if ticket is None: continue
                ok=ticket.count(f)>=placed[:slot+1].count(f)
                if elapsed[k]+params["credit_delay"]<=180: predicted+=70 if ok else 10
                if slot==2 and sorted(ticket)==sorted(placed):
                    complete+=1
                    if elapsed[k]+params["credit_delay"]+params["bonus_delay"]<=180: predicted+=100
    return dict(raw_used=usage[:7],rice_used=usage[7],nori_used=usage[8],cuts=added,slices_consumed=removed,
                placed=pieces,completed=complete,score_from_placements=predicted,score_actual=int(g["terminal"][1]))

def bounded_alignment(env,g):
    waited=[]; executed=0
    for a in map(int,g["acts"]):
        if a not in env.actions():
            start=env.now
            while a not in env.actions() and env.pending and env.pending[0][0]<=min(180,start+.5):
                env.advance(max(0,env.pending[0][0]-env.now))
            if a not in env.actions(): break
            waited.append(env.now-start)
        env.step(a); executed+=1
    return dict(executed=executed,extra_waits=len(waited),seconds=sum(waited))

def check(name="planning-reference"):
    manifest=json.loads((OUT/(name+".json")).read_text())
    network=np.loadtxt(OUT/manifest["model"],delimiter=",")
    with np.load(OUT/(name+".npz"),allow_pickle=False) as archive:
        if manifest["calibration"]:
            params=calibrate([data(archive,s) for s in manifest["calibration"]])
            write("planning-parameters.json",params)
        else: params=json.loads((OUT/"planning-parameters.json").read_text())
        independent_rules(params)
        runs=[]
        for seed in manifest["test"]:
            g=data(archive,seed); initial,replacements=orders(g["frames"])
            env=PlanningEnv(params);env.reset(seed,initial,replacements); env.now=(180000-g["obs"][0,0])/1000
            checks=[]; mismatch=None
            for i,(x,action) in enumerate(zip(g["obs"],g["acts"])):
                checks.append(compare_state(env,x))
                a=int(action); ids=env.actions()
                if a not in ids:
                    mismatch = dict(step=i, action=a, available=ids, model_time_s=env.now,
                                    reference_time_s=(180000-int(x[0]))/1000,
                                    model_board=env.board, reference_board=int(x[13]) if int(x[2]) == 3 else -1,
                                    model_rice=env.stock[7], reference_rice=int(x[8]))
                    break
                env.step(a)
            tape_final=None
            if mismatch is None:
                env.advance(180-env.now); tape_final=env.points
            early_score=env.points
            env.reset(seed,initial,replacements); env.now=(180000-g["obs"][0,0])/1000
            synchronized=bounded_alignment(env,g)
            env.reset(seed,initial,replacements); batch_play([env],network)
            rates={k:float(np.mean([r[k] for r in checks])) for k in checks[0]}
            runs.append(dict(seed=seed,decision_points=len(g["acts"]),executed=len(checks)-int(mismatch is not None),
                             mismatch=mismatch,prefix=rates,prefix_final_score=early_score,tape_final=tape_final,
                             bounded_alignment=synchronized,accounting=accounting(g,params),
                             reference_policy="sampled" if seed%2 else "greedy",independent_policy="greedy",real=int(g["terminal"][1]),
                             model_score=env.points,model_served=env.deliveries,external_order_exhaustions=env.external_exhaustions))
    report=dict(calibration=manifest["calibration"],tests=runs,rule_checks=True)
    write(name+"-recheck.json",report)
    print([(r["seed"],r["executed"],r["decision_points"],r["real"],r["model_score"]) for r in runs],flush=True)

def check_order_sampler():
    # Hold each of four opening orders fixed in turn and repeatedly draw its replacement.
    name = "planning-reference"
    manifest = json.loads((OUT / (name + ".json")).read_text())
    seed = manifest["calibration"][0]
    with np.load(OUT / (name + ".npz"), allow_pickle=False) as archive:
        initial = tickets(archive[f"{seed}_frames"][0])
    env = PlanningEnv()
    env.reset(385193, initial)
    draws = 20000
    rows = []
    for plate in range(4):
        other = env._other(plate)
        expected = probabilities(other)
        hits = np.zeros((7, 2), dtype=int)
        for _ in range(draws):
            order = env._order(plate)
            for fish in set(order):
                count = order.count(fish)
                assert count <= 2 and other[fish] + count <= 5
                hits[fish, 0] += 1
                hits[fish, 1] += count == 2
        observed = hits.ravel() / draws
        difference = np.abs(expected - observed)
        tolerance = 6 * np.sqrt(expected * (1 - expected) / draws) + 1 / draws
        assert np.all(difference <= tolerance)
        rows.append(dict(plate=plate, other=other, expected=expected.tolist(),
                         observed=observed.tolist(), max_abs_error=float(difference.max())))
    write("planning-orders.json", dict(initial=initial, draws_per_plate=draws, rng_seed=385193, rows=rows))
    print("max absolute probability error", max(row["max_abs_error"] for row in rows))

def benchmark():
    params=json.loads((OUT/"planning-parameters.json").read_text())
    network=np.loadtxt(OUT/"strategy-generation-1.csv",delimiter=",")
    output={}
    for n in (1,8):
        rows=[]
        for iteration in range(64):
            begin=time.perf_counter(); envs=[PlanningEnv(params) for _ in range(n)]
            for i,e in enumerate(envs):e.reset(29600+iteration*n+i)
            steps=batch_play(envs,network); wall=time.perf_counter()-begin
            rows.append(dict(wall_s=wall,steps=steps,scores=[e.points for e in envs]))
        output[str(n)]=dict(runs=rows,ms_per_game=1000*sum(r["wall_s"] for r in rows)/(n*len(rows)),
                            games_per_second=n*len(rows)/sum(r["wall_s"] for r in rows))
    write("planning-speed.json",output)
    print({n:r["ms_per_game"] for n,r in output.items()})

if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["pack", "check", "bench", "fresh", "orders"])
    p.add_argument("--dataset", choices=["planning-reference", "planning-fresh", "planning-holdout", "planning-policies", "planning-paired", "planning-tick-cal", "planning-tick-test", "planning-tick-confirm", "planning-tick-repeat"],
                   default="planning-reference")
    args = p.parse_args()
    if args.mode == "fresh":
        pack("planning-fresh")
        check("planning-fresh")
    elif args.mode == "orders":
        check_order_sampler()
    elif args.mode == "bench":
        benchmark()
    elif args.mode == "pack":
        pack(args.dataset)
    elif args.dataset in ("planning-policies", "planning-paired", "planning-tick-cal", "planning-tick-test", "planning-tick-confirm"):
        from planning_fidelity import evaluate
        evaluate(args.dataset)
    elif args.dataset == "planning-tick-repeat":
        from planning_frame_study import fixed_input_study
        write("planning-clock-repeats.json", dict(runs=fixed_input_study()))
    else:
        check(args.dataset)
