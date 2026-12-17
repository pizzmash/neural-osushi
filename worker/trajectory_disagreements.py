"""Compare the two inventory proposals with both policies continuing each branch."""
import numpy as np
import torch
from averaged_mc_fit import ROOT, REF
from fresh_trim_self import StudentInference
from planning_env import PlanningEnv, END_FRAME
from search_core import Position, branch_matrix, publish
from search_core import continuation_actions, greedy_returns
from search_report import interval
from token_state import ObservationHistory


def four_decisions(roots, proposals, policies, offset):
    """Follow each proposal's policy through four decisions, then finish with the student."""
    random=np.random.default_rng(64517+offset)
    futures=random.integers(1,2**62,size=(len(roots),8))
    returns=[]
    for side,net in enumerate(policies):
        branches=[]
        for (_,position,_,ids,_,_),options,draws in zip(roots,proposals,futures):
            for future in draws:
                branch=position.fork(future)
                branch.env.step(int(ids[options[side]]))
                branches.append(branch)
        for _ in range(3):
            live=[b for b in branches if b.env.frame<END_FRAME]
            if not live:
                break
            actions=continuation_actions(net,live,'transformer')
            for b,action in zip(live,actions):
                b.env.step(int(action))
        scores,_=greedy_returns(policies[0],branches,800,'terminal')
        returns.append(scores.reshape(-1,8))
    return returns[1]-returns[0]


def main(prefix=False):
    torch.set_num_threads(1)
    policies = [StudentInference(ROOT/'best.pt'), StudentInference(REF)]
    first = 75500000
    positions = []
    for seed in range(first, first+128):
        env = PlanningEnv(trim_decisions=True)
        env.reset(seed)
        positions.append(Position(env, ObservationHistory(True)))
    picked = {}
    counts = np.zeros(len(positions), dtype=int)
    rng = np.random.default_rng(755)
    live = list(range(len(positions)))
    while live:
        group = [positions[i] for i in live]
        state, ids, z, val = policies[0].observe(group)
        other = policies[1].observe(group)[2]
        nxt = []
        for i, s, a, logits, v, t in zip(live, state, ids, z, val, other):
            p = positions[i]
            proposal = [int(logits.argmax()), int(t.argmax())]
            if p.env.board < 0 and proposal[0] != proposal[1]:
                counts[i] += 1
                if rng.integers(counts[i]) == 0:
                    picked[i] = ((i, p.fork(0), s, a, logits, v), proposal)
            p.env.step(int(a[proposal[i % 2]]))
            if p.env.frame < END_FRAME:
                nxt.append(i)
        live = nxt
    records = []
    entries = [picked[i] for i in sorted(picked)]
    if prefix:
        import json
        original=json.loads((ROOT/'trajectory-disagreements.json').read_text())
        for off in range(0,len(entries),12):
            roots,options=zip(*entries[off:off+12])
            gains=four_decisions(roots,options,policies,off)
            for (i,p,_,a,_,_),cols,delta in zip(roots,options,gains):
                row=original['rows'][len(records)]
                assert (row['seed'],row['frame'],row['student_action'],row['teacher_action'])==(
                    first+i,p.env.frame,int(a[cols[0]]),int(a[cols[1]]))
                one=np.asarray(row['student_continuation'])
                records.append(dict(seed=first+i,one=one.tolist(),four=delta.tolist()))
        values=np.array([[np.mean(row[k]) for k in ('one','four')] for row in records])
        diff=values[:,1]-values[:,0]
        publish(ROOT/'trajectory-prefix.json',dict(roots=len(records),draws=8,branches=len(records)*16,
                four_mean=float(values[:,1].mean()),four_ci=interval(values[:,1]),
                four_minus_one=float(diff.mean()),four_minus_one_ci=interval(diff),rows=records))
        return
    for off in range(0, len(entries), 12):
        roots, options = zip(*entries[off:off+12])
        runs = []
        for policy in policies:
            _, scores, _ = branch_matrix(policy, roots, 2, 8, 800, np.random.default_rng(64517+off),
                                         False, options)
            runs.append(scores[:,1]-scores[:,0])
        for j,(i,p,_,a,_,_) in enumerate(roots):
            records.append(dict(seed=first+i,frame=p.env.frame,visited_by=['student','trajectory'][i%2],
                                student_action=int(a[options[j][0]]),teacher_action=int(a[options[j][1]]),
                                student_continuation=runs[0][j].tolist(),teacher_continuation=runs[1][j].tolist()))
    gains=np.array([[np.mean(r[k]) for k in ('student_continuation','teacher_continuation')] for r in records])
    report=dict(first=first,games=len(positions),roots=len(records),draws=8,branches=len(records)*32,
                gains={k:dict(mean=float(g.mean()),ci=interval(g)) for k,g in zip(('student','teacher'),gains.T)},
                both_favor_teacher=int(np.all(gains>0,axis=1).sum()),both_favor_student=int(np.all(gains<0,axis=1).sum()),
                opposite_sign=int((gains.prod(1)<0).sum()),ties_either=int(np.any(gains==0,axis=1).sum()),
                rows=records)
    publish(ROOT/'trajectory-disagreements.json',report)
    print({k:v for k,v in report.items() if k!='rows'},flush=True)


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('--prefix',action='store_true')
    main(cli.parse_args().prefix)
