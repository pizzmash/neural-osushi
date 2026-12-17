"""Compare two three-piece sequences from identical time-stamped kitchen observations."""
import argparse
import hashlib
from pathlib import Path
from kitchen_env import KitchenEnv
from schedule_eval import model, OUT
from experiment import save

class UnmatchedTrial(Exception):
    """A real episode did not reach or complete the specified comparison."""

def plates(s,fish):
    matches=[]
    for i in range(4):
        if not s[f"open_{i}"]: continue
        want=[s[f"want_{i}_{j}"] for j in range(3)]
        served=[s[f"served_{i}_{j}"] for j in range(3) if s[f"served_{i}_{j}"]>=0]
        if len(served)<3 and want.count(fish)>served.count(fish):
            matches.append((want[len(served)]!=fish,abs(i-s["plate_cursor"]),i))
    return sorted(matches)

def opportunity(s):
    if s["phase"] not in (1,2,4) or s["busy"] or s["board_making"] or s["board_moving"]: return False
    tuna=sum(s[f"fillet_{i}"]==0 for i in range(10))
    want=sum(max(0,sum(s[f"want_{i}_{j}"]==0 for j in range(3))-
                 sum(s[f"served_{i}_{j}"]==0 for j in range(3))) for _,_,i in plates(s,0))
    return tuna>=2 and want>=2 and bool(plates(s,5)) and s["raw_5"]==1 and s["rice"]>=3

def steer(s,fish):
    phase=s["phase"]
    if phase==2:
        if fish==0: return 4
        return 5 if s["tray_cursor"]==fish else (2 if s["tray_cursor"]<fish else 3)
    if phase==4:
        slots=[i for i in range(10) if s[f"fillet_{i}"]==fish]
        if not slots: return 6
        cur=s["fillet_cursor"]
        if cur in slots: return 5
        goal=slots[0]
        if goal//5!=cur//5: return 2 if goal//5>cur//5 else 3
        return 4 if goal>cur else 1
    if phase==1:
        raw,piece=s["board_raw"],s["board_piece"]
        return 5 if fish in (raw,piece) else 6
    if phase==0:
        if s["board_piece"]>=0 and s["board_piece"]!=fish:
            raise UnmatchedTrial("A different piece is already committed")
        possible=plates(s,fish)
        if not possible: raise UnmatchedTrial("Requested order disappeared")
        dest=possible[0][2]
        return 5 if dest==s["plate_cursor"] else (2 if dest>s["plate_cursor"] else 3)
    return 0

def branch(worker,seed,sequence):
    policy=model("both")
    prefix=[]
    fork=None
    handoff=None
    index=0
    refill=[]
    with KitchenEnv(worker,period_ms=policy["period_ms"],menu=policy,paired=True) as env:
        s,info=env.reset(seed)
        while True:
            if fork is None and handoff is None and opportunity(s):
                # Let outstanding scoring/animation callbacks settle. Both branches hand over
                # at the same fixed-clock decision boundary even if their approaches differ slightly.
                handoff=(s["time_ms"]//5000)*5000-600
            if fork is None and handoff is not None and s["time_ms"]<=handoff:
                if opportunity(s): fork=s.copy()
                else: handoff=None
            if fork is None:
                action=info["guide"] if handoff is None else 0
                prefix.append(action)
            elif index<len(sequence):
                action=steer(s,sequence[index])
            else: action=info["guide"]
            nxt,_,done,_,info=env.step(action)
            if fork is not None:
                if s["phase"]==0 and nxt["phase"]==6 and index<len(sequence): index+=1
                if not refill and nxt["raw_refill_5"]: refill.append(nxt["time_ms"])
                elif len(refill)==1 and not nxt["raw_refill_5"]: refill.append(nxt["time_ms"])
            s=nxt
            if done: break
        if fork is None or index!=len(sequence) or len(refill)!=2: raise UnmatchedTrial("Incomplete fork experiment")
        log=(env.out/"player.log").read_text(encoding="utf-8",errors="replace")
        events=[]
        for line in log.splitlines():
            if not line.startswith("SUSHI served "): continue
            t,plate,slot,f,mark=line.removeprefix("SUSHI served ").split("|")
            elapsed=fork["time_ms"]/1000-float(t)
            if elapsed<0: continue
            events.append(dict(seconds=round(elapsed,3),plate=int(plate),slot=int(slot),fish=int(f),correct=int(mark)>0))
        # A previously placed piece can receive its score after the fork.
        offset=next((i for i in range(min(2,len(events))) if [e["fish"] for e in events[i:i+3]]==sequence),None)
        if offset is None or not all(e["correct"] for e in events[offset:offset+3]):
            raise UnmatchedTrial("Game did not accept the three intended serves")
        inside=[e for e in events if refill[1]<=fork["time_ms"]-e["seconds"]*1000<=refill[0] and e["fish"]!=5]
        result=dict(sequence=sequence,fork=fork,events=events[offset:offset+3],final_score=env.result["score"],
                    prefix_steps=len(prefix),prefix_sha256=hashlib.sha256(bytes(prefix)).hexdigest(),
                    shrimp_refill_start_s=(fork["time_ms"]-refill[0])/1000,shrimp_refill_end_s=(fork["time_ms"]-refill[1])/1000,
                    other_fish_scored_during_refill=[e["fish"] for e in inside])
    return result,prefix

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("worker",type=Path)
    a=p.parse_args()
    candidates={5:[],0:[]}
    paired=None
    rejected=[]
    for _ in range(3):
        for seq in ([5,0,0],[0,0,5]):
            try:
                record,_=branch(a.worker,12400,seq)
            except UnmatchedTrial as err:
                rejected.append(dict(sequence=seq,reason=str(err)))
                continue
            candidates[seq[0]].append(record)
            for other in candidates[5-seq[0]]:
                if record["fork"]==other["fork"]:
                    paired=(record,other) if seq[0]==5 else (other,record)
                    break
            if paired: break
        if paired: break
    if not paired:
        save(OUT/"shrimp-order.json",dict(seed=12400,matched=False,attempts=candidates,rejected=rejected))
        print("No identical handoff. No causal score comparison.")
    else:
        first,second=paired
        save(OUT/"shrimp-order.json",dict(seed=12400,matched=True,identical_observation_fields=len(first["fork"]),
                                         shrimp_first=first,tuna_first=second))
        print([(r["sequence"],r["events"],r["final_score"]) for r in paired])
