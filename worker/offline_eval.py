"""Select on one cohort, then evaluate exactly one frozen direct policy on untouched games."""
import argparse
from collections import Counter
import json
import time
import numpy as np
import torch
from offline_model import load_direct
from offline_preferences import BASELINE, EXPECTED, ROOT, OUT, SELECT, TEST
from search_core import digest,publish
from search_eval import play,describe,PRESETS
from search_report import stats,pair,interval
from token_state import pack


class DirectInference:
    def __init__(self,path,device='cuda'):
        torch.set_num_threads(1)
        self.device=device
        self.net=load_direct(path,device)
        self.raw=getattr(self.net,'raw_only',False)
        self.seconds=0.;self.calls=0;self.states=0
    def observe(self,group):
        states=np.stack([p.observe() for p in group]);n=len(group)
        ids=np.full((n,16),-1,np.int16)
        if self.raw:
            for i,p in enumerate(group):
                actions=p.env.actions();ids[i,:len(actions)]=actions
            x=torch.empty(0,device=self.device)
        else:
            rows=np.empty((n,16,44),np.float32)
            for i,p in enumerate(group):
                actions,features=p.env.candidates(44);rows[i],ids[i]=pack(features,actions)
            x=rows
        z,v=self.arrays(states,x,ids)
        return states,ids,z,v
    def arrays(self,states,rows,ids):
        before=time.monotonic()
        with torch.inference_mode():
            z,v=self.net(torch.as_tensor(states,device=self.device),torch.as_tensor(rows,device=self.device),torch.as_tensor(ids,device=self.device))
            values=torch.cat((z,v[:,None]),1).cpu().numpy()
        self.seconds+=time.monotonic()-before;self.calls+=1;self.states+=len(ids)
        return values[:,:-1],values[:,-1]*100


def read(path):return json.loads(path.read_text())


def freeze(file,doc):
    if file.exists() and read(file)!=doc:raise ValueError(f'Changed locked specification {file}')
    if not file.exists():publish(file,doc)


def evaluate(label,path,phase,seed,count):
    file=OUT/phase/(label+'.json')
    config=dict(model=str(path.relative_to(ROOT)),sha256=digest(path),seed=seed,count=count,batch=128)
    r=read(file) if file.exists() else dict(config=config,rows=[],seconds=0.)
    if r['config']!=config:raise ValueError(file)
    if len(r['rows'])==count:return r
    net=DirectInference(path)
    for at in range(len(r['rows']),count,128):
        start=time.monotonic()
        upper=min(seed+count,seed+at+128)
        batch,_=play(net,PRESETS['policy'],range(seed+at,upper))
        r['rows'].extend(batch);r['seconds']+=time.monotonic()-start
        if len(r['rows'])==count:r['summary']=describe(r['rows'])
        publish(file,r)
        if at%1024==0:print(phase,label,len(r['rows']),flush=True)
    return r


def select(names):
    if digest(BASELINE)!=EXPECTED:raise ValueError('Baseline checkpoint changed')
    shortlist=[]
    for name in names:
        path=OUT/name/'best.pt';curve=read(OUT/name/'curve.json')
        if not (curve.get('finished') or curve.get('completed')):raise ValueError('Incomplete '+name)
        peak=max(row['paired']['mean'] for row in curve['curve'])
        if peak>0:shortlist.append((peak,name,digest(path)))
    shortlist.sort(reverse=True);shortlist=shortlist[:4]
    if not shortlist:raise ValueError('No improved development model')
    freeze(OUT/'shortlist.json',dict(seed=SELECT,count=3072,candidates=[dict(name=n,dev_gain=p,sha256=h) for p,n,h in shortlist]))
    base=evaluate('baseline',BASELINE,'selection',SELECT,3072)
    entries=[]
    for _,name,h in shortlist:
        path=OUT/name/'best.pt'
        if digest(path)!=h:raise ValueError(path)
        r=evaluate(name,path,'selection',SELECT,3072)
        entries.append(dict(name=name,model=str(path.relative_to(ROOT)),sha256=h,summary=r['summary'],
                            paired=pair(r['rows'],base['rows'])))
    eligible=[e for e in entries if e['summary']['avg']['wrong']==0 and e['summary']['tray_stall_rate']<=.01]
    if not eligible:raise ValueError("All candidates failed behavioral criteria")
    winner=max(eligible,key=lambda x:x['paired']['delta'])
    freeze(OUT/'selection.json',dict(reference=EXPECTED,winner=winner,arms=entries,test_seed=TEST,test_n=6144))
    print('Selected',winner['name'],winner['paired'],flush=True)


def final():
    locked=read(OUT/'selection.json');arm=locked['winner'];path=ROOT/arm['model']
    if digest(BASELINE)!=EXPECTED or digest(path)!=arm['sha256']:raise ValueError('Changed finalist')
    base=evaluate('baseline',BASELINE,'final',TEST,6144)
    cand=evaluate(arm['name'],path,'final',TEST,6144)
    before,after=base['rows'],cand['rows']
    seeds=list(range(TEST,TEST+6144))
    if [r['seed'] for r in before]!=seeds or [r['seed'] for r in after]!=seeds:raise ValueError('Unpaired rows')
    def summarize(r):
        s=stats(r['rows']);s['distribution']=dict(sorted(Counter(str(x['score']) for x in r['rows']).items()))
        s.update(behavior=r['summary']['avg'],long_wait_rate=r['summary']['long_wait_rate'],tray_stall_rate=r['summary']['tray_stall_rate'])
        return s
    result=dict(comparison=pair(after,before),baseline=summarize(base),candidate=summarize(cand),behavior_delta={})
    for metric in ('delivered','finish','finish_last10','prep','advance_cut','speculative_prep','other_refill_serves','wait_s','trap_s'):
        diff=np.array([r[metric]-b[metric] for r,b in zip(after,before)])
        result['behavior_delta'][metric]=dict(mean=float(diff.mean()),ci=interval(diff))
    publish(OUT/'simulation-result.json',result)
    print('Test',result['comparison'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','final']);p.add_argument('names',nargs='*');a=p.parse_args()
    select(a.names) if a.phase=='select' else final()
