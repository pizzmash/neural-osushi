"""Estimate where an extra search is worth time, using independent halves of its future draws."""
import argparse
from collections import defaultdict
from functools import lru_cache
import json
import numpy as np
from search_core import RUN,digest,publish

def keys(s,ids,z):
    legal=int((ids>=0).sum());h=np.partition(z[:legal],-2)[-2:]
    gap=float(h.max()-h.min())
    time=min(5,int((1-float(s[0,0]))*6))
    board=int(s[0,6]>.5)
    margin=int(np.searchsorted([.7,2.,4.5],gap))
    almost=int(np.max(s[10:14,1])>.6)
    tight=int(s[0,2]<.31 or np.any(s[8:10,1]>.5))
    a=f"{time}-{board}";b=f"{a}-{margin}";c=f"{b}-{almost}-{tight}"
    return a,b,c
def predict(table,key):
    v=table["mean"]
    for k in key:
        count,total=table["groups"].get(k,(0,0.))
        v=(total+45*v)/(count+45)
    return v
@lru_cache(4)
def load(name):
    return json.loads((RUN/(name+".json")).read_text())
def eligible(name,s,a,z):
    if not name:return True
    table=load(name)
    return predict(table,keys(s,a,z))>=table['threshold']
def fit(a):
    tests=[];training=[];files=[]
    for j in range(a.shards):
        name=RUN/a.data/f"shard-{j:04}.npz";files.append(digest(name))
        with np.load(name) as d:
            for s,ids,z,seed,opts,q in zip(d["state"],d["ids"],d["logits"],d["seeds"],d["options"],d["returns"]):
                q=q[(opts>=0)][:3];parts=np.array_split(q,2,axis=1);cross=[]
                for select,estimate in (parts,parts[::-1]):
                    diff=select-select[0];gain=diff.mean(1)-.45*diff.std(1,ddof=1)/np.sqrt(select.shape[1])
                    k=int(gain.argmax()) if gain.max()>5 else 0
                    cross.append(float((estimate[k]-estimate[0]).mean()))
                row=(keys(s,ids,z),float(np.mean(cross)),int(seed))
                (tests if seed%7==0 else training).append(row)
    groups=defaultdict(lambda:[0,0.])
    for key,y,_ in training:
        for k in key:groups[k][0]+=1;groups[k][1]+=y
    tab=dict(mean=float(np.mean([y for _,y,_ in training])),groups=dict(groups),files=files,n=len(training))
    scores=np.array([predict(tab,k) for k,_,_ in training]);tab['threshold']=float(np.quantile(scores,a.quantile))
    estimated=np.array([predict(tab,k) for k,_,_ in tests]);values=np.array([y for _,y,_ in tests])
    keep=estimated>=tab['threshold'];tab['validation']=dict(n=len(tests),episodes=len(set(r[2] for r in tests)),coverage=float(keep.mean()),
        selected_delta=float(values[keep].mean()),other_delta=float(values[~keep].mean()),all_delta=float(values.mean()))
    publish(RUN/(a.name+".json"),tab);print(tab['validation'])
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("name");p.add_argument("data");p.add_argument("--shards",type=int,default=16)
    p.add_argument("--quantile",type=float,default=.75);fit(p.parse_args())
