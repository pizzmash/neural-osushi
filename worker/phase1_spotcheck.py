"""Check individual diagnostic hypotheses with held-out future orders. No optimization."""
import argparse
import random

import numpy as np
import torch

from fresh_trim_self import StudentInference
from phase1_replay import OUT, profile, read, sha, write
from phase1_report import action_list
from planning_env import PlanningEnv, END_FRAME
from search_core import Position, greedy_returns
from token_state import ObservationHistory


def check(net,seed,kind,draws):
    actions=action_list(seed)
    m,trace=profile((seed,actions),True)
    index=m[{'loop':'loop_at','wait':'wait_at','nori':'nori_at'}[kind]]
    assert index>=0
    if kind=='loop': index+=1
    pos=Position(PlanningEnv(trim_decisions=True),ObservationHistory(True))
    pos.env.reset(seed)
    for a in actions[:index]:
        pos.observe()
        pos.env.step(a)
    _,ids,logits,_=net.observe([pos])
    codes=ids[0]
    selected=actions[index]
    assert selected==codes[logits[0].argmax()] and trace[index]['frame']==pos.env.frame
    if kind=='loop':
        assert selected==32 and pos.env.first_cut_ticks is not None and not pos.env.visit_trim
        alt=33
    else:
        # Pick the strongest different serving/preparation proposal without seeing returns.
        alt=next(int(codes[j]) for j in np.argsort(-logits[0])
                 if 0<=codes[j]<31 and codes[j]!=selected and
                 (kind!='nori' or codes[j]//4 not in (3,4)))
    rng=random.Random(618252+seed)
    positions=[]
    for n in range(draws+1):
        future=rng.randrange(2**62)
        for move in (selected,alt):
            # The first pair replays the logged episode. Other pairs get independent futures.
            p=pos.fork(future)
            if n==0:p.env.rng.setstate(pos.env.rng.getstate())
            p.env.step(move)
            positions.append(p)
    points,_=greedy_returns(net,positions,1200,leaf='terminal')
    assert all(p.env.frame==END_FRAME for p in positions)
    scores=points.reshape(-1,2).astype(int)
    assert scores[0,0]==m['score']
    diff=scores[1:,1]-scores[1:,0]
    report=dict(seed=seed,kind=kind,index=index,frame=pos.env.frame,stock=pos.env.stock,
                selected=selected,alternative=alt,logged_order_scores=scores[0].tolist(),
                future_pairs=draws,mean_delta=float(diff.mean()),wins=int((diff>0).sum()),
                ties=int((diff==0).sum()),losses=int((diff<0).sum()),
                mean_scores=scores[1:].mean(0).tolist(),pairs=scores[1:].tolist())
    write(OUT/'spotchecks'/f'{seed}-{kind}.json',report)
    print(seed,kind,selected,alt,scores[0],report['mean_delta'],report['wins'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cases',nargs='+',help='SEED/loop or SEED/wait or SEED/nori')
    args=parser.parse_args()
    path=OUT.parent/'paired/candidate.pt'
    assert sha(path)==read(OUT/'protocol.json')['model']
    torch.set_num_threads(1)
    agent=StudentInference(path)
    for s in args.cases:
        seed,kind=s.split('/')
        check(agent,int(seed),kind,32)
