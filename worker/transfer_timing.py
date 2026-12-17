"""Separate cold-process timing variation, local rule errors, and whole-policy divergence."""
from collections import Counter
from itertools import combinations
import json
from pathlib import Path
import tempfile
import numpy as np

from planning_env import END_FRAME, OUT, PlanningEnv, SCENE_STEP, scene_duration_extra
from planning_eval import NAMES, data, orders, write
from planning_fidelity import closed_loop, new_env
from planning_frame_study import revision_factory


def lock_events(x):
    stock_flags = x[:,19:32:2]
    locked = x[:,12].astype(int)
    rises = np.flatnonzero(np.diff(locked)==1)+1
    falls = np.flatnonzero(np.diff(locked)==-1)+1
    spans = Counter()
    for a in rises:
        b=falls[falls>a]
        if b.size: spans[int(b[0]-a)]+=1
    arrivals = Counter()
    for item in range(7):
        bits=stock_flags[:,item]
        ends=np.flatnonzero(np.diff(bits)==-1)+1
        for a in np.flatnonzero(np.diff(bits)==1)+1:
            b=ends[ends>a]
            if len(b):
                b=int(b[0])
                left=next((j for j in range(19) if a+j < len(locked) and not locked[a+j]),18)
                ahead=int(stock_flags[a-1].sum())
                arrivals["completed"]+=1
                arrivals["old_exact"]+=int(b-a==884+18*ahead)
                arrivals["residual_exact"]+=int(b-a==884+18*ahead+left)
                arrivals["active_time_exact"]+=int(b-a-int(locked[a:b].sum())==884)
                arrivals["arrival_opens_lock"]+=int(locked[b] and not locked[b-1])
                arrivals["arrival_restores_stock"]+=int(x[b,18+2*item]>x[b-1,18+2*item])
    return spans,arrivals


def phases(g, motor, clock):
    phases=motor[:,2]%16
    transitions=motor[np.r_[True,phases[1:]!=phases[:-1]]]
    snap=g["frames"]
    counts=Counter()
    counts["clock_readings"]=len(clock)
    origin=g["scene_start_frame"]
    predicted=np.float32((origin+np.arange(len(clock)))*SCENE_STEP)
    counts["rounded_clock_difference"]=int(np.sum(predicted!=clock))
    for j in np.flatnonzero(transitions[:-1,2]%16==6):
        a=transitions[j,0]-1
        if a+3>=len(clock): continue
        dt=int(transitions[j+1,0]-transitions[j,0])
        counts["returns"]+=1
        counts["return_clock_exact"]+=int(dt==4+int(clock[a+3]-clock[a]<np.float32(.05)))
        counts["return_origin_exact"]+=int(dt==4+scene_duration_extra(origin,a+1,3))
    changes=np.flatnonzero(np.diff(((motor[:,2]&32)!=0).astype(int))!=0)+1
    for j,k in zip(changes,changes[1:]):
        a=motor[j,0]-1
        if a+12>=len(clock) or not (motor[j,2]&32) or motor[j,1]!=1 or snap[a,2] not in (2,4):continue
        dt=int(motor[k,0]-motor[j,0])
        counts["selections"]+=1
        counts["selection_clock_exact"]+=int(dt==13+int(clock[a+12]-clock[a]<np.float32(.2)))
    decisions = np.searchsorted(-snap[:,0],-g["obs"][:,0])
    for a in decisions:
        if a<1 or a+20>=len(clock) or snap[a,2]!=3 or snap[a,14]>=snap[a-1,14]:
            continue
        released = np.flatnonzero(snap[a:a+20,6]==0)
        if released.size:
            counts["cut_recoveries"]+=1
            counts["cut_recovery_exact"]+=int(released[0]==13+scene_duration_extra(origin,int(a),12))
    for j in np.flatnonzero((motor[:-1,2]^motor[1:,2])&16)+1:
        counts["lock_edges"]+=1
        counts["lock_edges_late"]+=int(motor[j,1]==2)
    return counts


def repeated():
    manifest=json.loads((OUT/"transfer-repeat.json").read_text())
    records=[]
    with np.load(OUT/"transfer-repeat.npz") as ar, np.load(OUT/"transfer-repeat-motor.npz") as motor:
        for seed in manifest["test"]:
            for pad in (0,1,180):
                rs=[r for r in manifest["runs"] if r["seed"]==seed and r["pad"]==pad]
                assert len(rs)==3
                pairs=[]
                for l,r in combinations(rs,2):
                    x,y=(data(ar,c["case_id"]) for c in (l,r))
                    assert np.array_equal(x["frames"][0],y["frames"][0])
                    dx,dy=x["acts"],y["acts"]
                    n=min(len(dx),len(dy))
                    diff=np.flatnonzero(dx[:n]!=dy[:n])
                    same=int(diff[0]) if len(diff) else n
                    tx,ty=(np.searchsorted(-g["frames"][:,0],-g["obs"][:same,0])+1 for g in (x,y))
                    dx=abs(tx-ty)
                    diff=np.flatnonzero((x["frames"]!=y["frames"]).any(axis=1))
                    first=None
                    if len(diff):
                        f=int(diff[0])
                        keys=[motor[c["case_id"]+"_keys"] for c in (l,r)]
                        first=dict(frame=f+1, fields=[NAMES[i] for i in np.flatnonzero(x["frames"][f]!=y["frames"][f])],
                                   matching_previous_inputs=bool(np.array_equal(keys[0][:f],keys[1][:f])),
                                   phase=[int(g["frames"][f,2]) for g in (x,y)])
                    pairs.append(dict(reps=[l["rep"],r["rep"]],same_decisions=same,
                        exact_actions=same==len(x["acts"])==len(y["acts"]),score_gap=abs(l["score"]-r["score"]),
                        mean_frame_gap=float(dx.mean()),max_frame_gap=int(dx.max()),last_common_gap=int(dx[-1]), first=first))
                s=[r["score"] for r in rs]
                records.append(dict(seed=seed,policy=rs[0]["policy"],pad=pad,scores=s,
                                    sample_sd=float(np.std(s,ddof=1)),range=max(s)-min(s),pairs=pairs))
    return records


def first_native_splits():
    """Predict the first disagreement between two cold launches from their initial clocks."""
    name="transfer-scene-repeat"
    manifest=json.loads((OUT/(name+".json")).read_text())
    rows=[]
    with np.load(OUT/(name+".npz")) as ar, np.load(OUT/(name+"-motor.npz")) as probe:
        for seed in manifest["test"]:
            rs=[r for r in manifest["runs"] if r["seed"]==seed]
            for left,right in combinations(rs,2):
                keys=[r["case_id"] for r in (left,right)]
                gs=[data(ar,k) for k in keys]
                starts=[g["scene_start_frame"] for g in gs]
                x,y=[g["frames"] for g in gs]
                diffs=np.flatnonzero((x!=y).any(axis=1))
                row=dict(seed=seed,reps=[left["rep"],right["rep"]],origins=starts,scores=[left["score"],right["score"]])
                rows.append(row)
                if not diffs.size:
                    row["first_frame"]=None
                    continue
                index=int(diffs[0]); first=index+1
                row.update(first_frame=first,fields=[NAMES[j] for j in np.flatnonzero(x[index]!=y[index])],
                           prior_keys_equal=bool(np.array_equal(*(probe[k+"_keys"][:index] for k in keys))))
                for kind,ticks,flag in (("return",3,6),("selection",12,32)):
                    histories=[]
                    for key in keys:
                        v=probe[key]
                        bits=(v[:,2]%16==flag) if kind=="return" else (v[:,2]&flag)!=0
                        hits=np.flatnonzero(bits[1:] & ~bits[:-1])+1
                        hits=[j for j in hits if first-(ticks+4)<=v[j,0]<first and v[j,1]==1]
                        if not hits: break
                        j=hits[-1]
                        if kind=="selection" and v[j,2]%16 not in (1,3): break
                        end=np.flatnonzero(~bits[j+1:])
                        if not end.size:break
                        histories.append((int(v[j,0]),int(v[j+1+end[0],0])+1))
                    if len(histories)!=2 or histories[0][0]!=histories[1][0]:continue
                    began=histories[0][0]
                    predicted=[began+ticks+2+scene_duration_extra(origin,began,ticks) for origin in starts]
                    actual=[h[1] for h in histories]
                    if predicted==actual and min(actual)==first and max(actual)>first:
                        row.update(explained_by=kind,started=began,predicted=predicted,observed=actual)
                        break
    return rows


def episode(g, row, factory, measured, network, draws):
    record=dict(g)
    if not measured: record.pop("scene_start_frame",None)
    seed=row["seed"]
    e=new_env(record,seed,factory=factory)
    native=np.searchsorted(-g["frames"][:,0],-g["obs"][:,0])+1
    deltas=[]
    for f,a in zip(native,g["acts"]):
        deltas.append(int(round(e.now*60)-int(f)))
        if int(a) not in e.actions():break
        e.step(int(a))
    else:
        e.advance(180-e.now)
    c=closed_loop(record,seed,row["policy"],network,draws,factory)
    first=next((i for i,d in enumerate(deltas) if d),None)
    return dict(native=row["score"],score=c["score"],frame_mae=float(np.mean(np.abs(deltas))),
                first_timing_error=first, first_delta=None if first is None else deltas[first],
                n_compared=len(deltas),n_recorded=len(native),
                full_actions=c["common_prefix"]==len(g["acts"])==c["model_decisions"] and c["episode_complete"])


def evaluate(name, factories, probes):
    rows=[]; spans, arrivals, timing = Counter(),Counter(),Counter()
    manifest=json.loads((OUT/(name+".json")).read_text())
    with np.load(OUT/(name+".npz")) as ar:
        for row in manifest["runs"]:
            key=row["case_id"]; g=data(ar,key); s,v=lock_events(g["frames"]); spans.update(s); arrivals.update(v)
            if probes is not None:
                timing.update(phases(g,probes[key],probes[key+"_clocks"]))
            network=np.loadtxt(OUT/row["network"],delimiter=",")
            trials={v:episode(g,row,ctor,v=="measured",network,ar.get(key+"_draws"))
                    for v,ctor in factories.items() if v!="measured" or probes is not None}
            rows.append(dict(case=key,runs=trials))
    stats={}
    for v in rows[0]["runs"]:
        results=[r["runs"][v] for r in rows]
        d=np.array([a["score"]-a["native"] for a in results if a["score"] is not None])
        n=sum(a["n_compared"] for a in results)
        stats[v]=dict(complete_scores=len(d), exact_scores=int(sum(d==0)),mae=float(np.mean(abs(d))),
                      maximum=int(np.max(abs(d))),exact_actions=sum(a["full_actions"] for a in results),
                      mean_frame_error=sum(a["frame_mae"]*a["n_compared"] for a in results)/n)
    return dict(locks=spans, arrivals=arrivals, timers=timing,summary=stats,cases=rows)


def validate():
    from planning_clock_checks import boundary_checks
    from planning_frame_study import boundary_checks as phase_checks
    boundary_checks()
    phase_checks()
    e=PlanningEnv()
    e.blocked_until_frame=e.frame+11
    assert e._raw_refill_duration()==895
    e.due_frame[0]=e.frame+50
    e.refilling[0]=True
    assert e._raw_refill_duration()==913


if __name__=="__main__":
    validate()
    out={}
    with tempfile.TemporaryDirectory() as d:
        fs={"old":revision_factory("736ec6d",Path(d)),"refill_fix":revision_factory("3956470",Path(d)),
            "unobserved":PlanningEnv,"measured":PlanningEnv}
        datasets=["planning-tick-confirm","transfer-scene","transfer-scene-holdout","transfer-pairs","transfer-candidate"]
        if (OUT/"transfer-extension.npz").exists(): datasets.append("transfer-extension")
        for name in datasets:
            if name.startswith("transfer-scene"):
                with np.load(OUT/(name+"-motor.npz")) as ar: out[name]=evaluate(name,fs,ar)
            else:
                out[name]=evaluate(name,fs,None)
            print(name,out[name]["summary"],flush=True)
    out["fixed_condition_repeats"]=repeated()
    if (OUT/"transfer-scene-repeat-motor.npz").exists():
        out["first_native_splits"]=first_native_splits()
    write("transfer-timing.json",out)
