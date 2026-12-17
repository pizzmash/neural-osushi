"""Calibrate first-cut score thresholds on episodes, then evaluate a locked policy."""
from collections import defaultdict
import copy
import time
import numpy as np
import torch
from search_core import digest, publish
from search_report import stats, pair
from train_trim import DEST, END_FRAME, games, inputs, model, start

RUN = DEST.parent/'calibrated'
GRID = [(fresh,revisit) for fresh in (0.,8.,15.) for revisit in (15.,35.,65.)]


@torch.no_grad()
def compare(net,seed,count):
    # All settings share the exact trajectory up to their first disagreement.
    # At a split, copy both the kitchen and its order RNG at the current state.
    scores=np.empty((len(GRID),count),int)
    fresh_returns=np.zeros_like(scores)
    reentries=np.zeros_like(scores)
    for at in range(0,count,64):
        live=[(start(seed+i),i,tuple(range(len(GRID)))) for i in range(at,min(at+64,count))]
        while live:
            st,x,ids=inputs([p for p,_,_ in live])
            logits,_=net(st,x,ids)
            greedy=ids.gather(1,logits.argmax(1,keepdim=True)).flatten().tolist()
            leave=logits[:,0].tolist() # At first cut the candidates are [32,33].
            nxt=[]
            for j,(p,i,variants) in enumerate(live):
                groups=defaultdict(list)
                entry=p.env.first_cut_ticks is not None
                fresh=p.env.visit_trim
                for v in variants:
                    a=greedy[j]
                    if entry:
                        a=32 if leave[j]>=GRID[v][0 if fresh else 1] else 33
                        if a==32:
                            (fresh_returns if fresh else reentries)[v,i]+=1
                    groups[a].append(v)
                for g,(a,vs) in enumerate(groups.items()):
                    pos=p
                    if g<len(groups)-1:
                        pos=p.with_rng(copy.copy(p.env.rng))
                    pos.env.step(a)
                    if pos.env.frame>=END_FRAME:
                        scores[vs,i]=pos.env.points
                    else:
                        nxt.append((pos,i,vs))
            live=nxt
    return [dict(fresh=f,reentry=r,mean=float(scores[i].mean()),fresh_returns=int(fresh_returns[i].sum()),
                 reentry_returns=int(reentries[i].sum())) for i,(f,r) in enumerate(GRID)]


def run():
    before=time.monotonic()
    RUN.mkdir(exist_ok=True)
    source=DEST/'best.pt'
    net=model(source)
    dev_seed,n=43000000,512
    curve=compare(net,dev_seed,n)
    active=[c for c in curve if c['fresh_returns']>0]
    chosen=max(active or curve,key=lambda c:(c['mean'],-c['reentry_returns'],-abs(c['fresh']-15)))
    ck=torch.load(source,map_location='cpu')
    ck.update(fresh_margin=chosen['fresh'],reentry_margin=chosen['reentry'])
    torch.save(ck,RUN/'best.pt')
    publish(RUN/'selection.json',dict(seed=dev_seed,count=n,curve=curve,chosen=chosen,
                                    sha256=digest(RUN/'best.pt'),seconds=time.monotonic()-before))
    print('selected',chosen,flush=True)
    test_seed,n=44000000,1024
    net=model(RUN/'best.pt')
    results={}
    for mode in ('new','ablate','forced','legacy'):
        results[mode]=games(net,test_seed,n,mode)
        publish(RUN/f'{mode}.json',results[mode])
        print(mode,stats(results[mode])['mean'],flush=True)
    summary={}
    for mode,rows in results.items():
        summary[mode]=dict(**stats(rows),**{k:sum(r.get(k,0) for r in rows) for k in
            ('wrong','fresh_return','reentry_return','trim_during_rice_refill','trim_cancelled_serve')},
            fresh_games=sum(r.get('fresh_return',0)>0 for r in rows),
            max_reentry_returns=max(r.get('reentry_return',0) for r in rows))
    publish(RUN/'heldout.json',dict(seed=test_seed,count=n,models=summary,
            paired={k:pair(results['new'],results[k]) for k in ('ablate','forced','legacy')},
            seconds=time.monotonic()-before,sha256=digest(RUN/'best.pt')))


if __name__=='__main__':
    run()
