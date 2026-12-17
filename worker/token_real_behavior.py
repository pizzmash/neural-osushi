"""Compare strategic decisions observed in actual reference-player logs on the same seeds."""
import json
from collections import defaultdict
import numpy as np
from planning_eval import tickets,given
from token_rollout import RUN
from train_tokens import write

def measure(record):
    root=RUN.parents[1]
    log=root/record["path"].replace("\\","/")/"player.log"
    stats=dict(served=0,completed=0,completed_last10=0,more=0,prep=0,prep_no_rice=0,prep_beyond_visible=0)
    for line in log.read_text(errors="replace",encoding="utf8").splitlines():
        if line.startswith("SUSHI served "):
            t,p,slot,f,mark=line[13:].split("|")
            stats["served"]+=1
            stats["completed"]+=int(slot)==2
            stats["completed_last10"]+=int(slot)==2 and float(t)<=10
        elif line.startswith("SUSHI event "):
            key,_,obs,_=line[12:].split("|",3)
            a=int(key)
            stats["more"]+=a==33
            if 28<=a<31:
                f=a-28
                x=np.fromstring(obs,sep=",",dtype=int)
                stats["prep"]+=1
                stats["prep_no_rice"]+=x[8]==0
                demand=sum(max(0,t.count(f)-g.count(f)) for t,g in zip(tickets(x),given(x)) if t is not None)
                stats["prep_beyond_visible"]+=int((x[32:42]==f).sum())>=demand
    if stats["served"]!=record["served"]:raise RuntimeError("Incomplete delivery log")
    return stats

def main():
    cohorts=dict(common24=["native-controls","native-candidates","native-raw","native-final24"],
                 confirmation32=["native-confirmation-control","native-confirmation-model","native-raw-final","native-scale32"])
    results={}
    for key,files in cohorts.items():
        collection=defaultdict(list)
        for file in files:
            path=RUN/(file+".json")
            if not path.exists():continue
            for rec in json.loads(path.read_text()):
                collection[rec["model"]].append(measure(rec))
        results[key]={name:{field:float(np.mean([s[field] for s in stats])) for field in stats[0]}
                      for name,stats in collection.items()}
    write(RUN/"real-behavior.json",results)
    print(results["confirmation32"],flush=True)

if __name__=="__main__":main()
