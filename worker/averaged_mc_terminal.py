"""Replay search games and remeasure selected early decisions to the actual terminal score."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import numpy as np
import torch
from averaged_mc_data import ROOT, TRAIN, GAMES, PARENT, PARENT_HASH, StudentInference
from fresh_trim_train import digest
from offline_eval import read
from planning_env import END_FRAME, PlanningEnv
from search_core import Position, atomic_npz, branch_matrix, publish
from token_state import ObservationHistory


def remeasure(task):
    index,remaining=task
    torch.set_num_threads(1)
    start=time.monotonic()
    stem=f'part-{index:03d}'
    path=ROOT/'search'/f'{stem}.npz'
    target=ROOT/('terminal-rest' if remaining else 'terminal')/path.name
    marker=target.with_suffix('.json')
    original=read(path.with_suffix('.json'))
    assert digest(path)==original['sha256'] and original['parent']==PARENT_HASH
    if marker.exists():
        info=read(marker)
        assert info['source']==original['sha256'] and digest(target)==info['sha256']
        return
    with np.load(path) as archive:
        data={k:archive[k] for k in ('frame','seed','options','action','logits','returns','ids','points')}
    rng=np.random.default_rng((196843 if remaining else 161702)+index)
    seeds=np.arange(TRAIN+index*GAMES,TRAIN+(index+1)*GAMES)
    net=StudentInference(PARENT)
    pos=[]
    selected=set()
    by_frame={}
    prior=set()
    if remaining:
        old=ROOT/'terminal'/path.name
        assert read(old.with_suffix('.json'))['sha256']==digest(old)
        with np.load(old) as src:
            prior=set(src['rows'].tolist())
    for seed in seeds:
        env=PlanningEnv(trim_decisions=True)
        env.reset(int(seed))
        pos.append(Position(env,ObservationHistory(True)))
        idx=np.flatnonzero(data['seed']==seed)
        for j in idx:
            by_frame[int(seed),int(data['frame'][j])]=int(j)
        early=idx[data['frame'][idx]<END_FRAME-36*60]
        if remaining:
            selected.update(set(early)-prior)
            continue
        changed=early[data['action'][early]!=data['options'][early,0]]
        shortlist=rng.choice(changed,min(2,len(changed)),replace=False)
        rest=np.setdiff1d(early,shortlist)
        selected.update([*shortlist,*rng.choice(rest,min(len(rest),3-len(shortlist)),replace=False)])
    live=list(range(GAMES))
    roots=[]
    while live:
        states,ids,logits,values=net.observe([pos[i] for i in live])
        nxt=[]
        for i,s,a,z,v in zip(live,states,ids,logits,values):
            p=pos[i]
            j=by_frame.get((int(seeds[i]),p.env.frame))
            col=int(z.argmax())
            if j is not None:
                assert p.env.points==data['points'][j] and np.array_equal(a,data['ids'][j])
                if j in selected:
                    roots.append((j,p.fork(0),s,a,z,v))
                col=data['action'][j]
            p.env.step(int(a[col]))
            if p.env.frame<END_FRAME:
                nxt.append(i)
        live=nxt
    assert len(roots)==len(selected) and [p.env.points for p in pos]==original['scores']
    rows=[];tables=[];branches=decisions=0
    for start_at in range(0,len(roots),12):
        group=roots[start_at:start_at+12]
        indices=[r[0] for r in group]
        original_opt=data['options'][indices]
        options,q,count=branch_matrix(net,group,3,8,800,rng,False,[o[o>=0] for o in original_opt])
        assert np.array_equal(options,original_opt)
        rows.extend(indices)
        tables.extend(q)
        branches+=int(np.isfinite(q).sum())
        decisions+=count
    atomic_npz(target,rows=np.asarray(rows),returns=np.stack(tables))
    publish(marker,dict(source=original['sha256'],sha256=digest(target),parent=PARENT_HASH,games=GAMES,
                        replay_matched=GAMES,roots=len(rows),branches=branches,decisions=decisions,
                        seconds=time.monotonic()-start))
    print('Terminal',index,len(rows),branches,flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--parts',type=int,default=16)
    cli.add_argument('--start',type=int,default=0)
    cli.add_argument('--workers',type=int,default=3)
    cli.add_argument('--remaining',action='store_true',help='Confirm every previously unsampled early root')
    args=cli.parse_args()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
        list(pool.map(remeasure,[(index,args.remaining) for index in range(args.start,args.parts)]))
