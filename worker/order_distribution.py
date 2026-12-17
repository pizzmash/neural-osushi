"""Validate next-order probabilities against unambiguous ticket changes in recorded games."""
import csv
import json
import math
from collections import Counter
from pathlib import Path
from experiment import ROOT, save

WEIGHTS=(24,25,25,10,10,20,21)

def runs(node):
    if isinstance(node,dict):
        if "seed" in node and "path" in node: yield node
        else:
            for item in node.values(): yield from runs(item)
    elif isinstance(node,list):
        for item in node: yield from runs(item)

def measure(path):
    previous=None
    events=violations=0
    total_loss=0.
    counts=Counter()
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            current=row["orders"].split("/")
            if current==previous: continue
            prior,previous=previous,current
            if prior is None: continue
            changed=[i for i in range(4) if prior[i]!=current[i]]
            if len(changed)!=1 or current[changed[0]]=="-": continue
            index=changed[0]
            active=Counter(int(f) for i,ticket in enumerate(current) if i!=index and ticket!="-"
                           for f in ticket.split("."))
            new=Counter()
            for f in map(int,current[index].split(".")):
                valid=[j for j in range(7) if active[j]+new[j]<5 and new[j]<2]
                if f not in valid:
                    violations+=1
                else:
                    total_loss-=math.log(WEIGHTS[f]/sum(WEIGHTS[j] for j in valid))
                counts[f]+=1
                new[f]+=1
            events+=1
    return counts,events,violations,total_loss

if __name__=="__main__":
    paths={}
    for name in sorted((ROOT/"results").glob("*.json")):
        for row in runs(json.loads(name.read_text(encoding="utf-8"))):
            if row["seed"] in paths: continue
            path=ROOT/Path(row["path"])/"trace.csv"
            if path.is_file(): paths[row["seed"]]=path
    counts=Counter()
    events=violations=0
    loss=0.
    traced={}
    for seed,path in sorted(paths.items()):
        c,n,v,l=measure(path)
        traced[seed]=n
        counts.update(c)
        events+=n
        violations+=v
        loss+=l
    save(ROOT/"results/order-distribution.json",dict(
        unfiltered_integer_counts=WEIGHTS, ticket_limit=2, active_limit=5, trace_games=len(traced),
        ticket_changes=events, draws=sum(counts.values()), forbidden_draws=violations,
        observed=[counts[i] for i in range(7)],
        conditional_nats_per_draw=None if violations or not events else loss/sum(counts.values()),
        uniform_independent_nats_per_draw=math.log(7), events_by_seed=traced))
    print(events,violations,counts,flush=True)
