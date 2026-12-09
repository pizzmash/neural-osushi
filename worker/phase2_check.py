"""Replay a stratified sample with the original RNG, then check stored branches and split isolation."""
import argparse
import numpy as np
import torch

from phase1_replay import OUT as SOURCE, Monitor, read, sha, write
from phase1_report import action_list
from phase2_report import OUT, GROUPS, load, outcomes
from phase2_search import MODEL, SEED, DRAWS, apply_move
from fresh_trim_self import StudentInference
from search_core import Position, continuation_actions
from token_state import ObservationHistory
from planning_env import END_FRAME


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    args=parser.parse_args()
    torch.set_num_threads(1)
    d,spec,counts=load(args.preview)
    net=StudentInference(MODEL)
    rng=np.random.default_rng(84163)
    # Deliberately scramble only the check draws. This cannot affect any of the three choices.
    a=outcomes(d,spec)
    mixed=d['outcomes'].copy()
    mixed[:,:,spec['selection_draws']:]=rng.integers(0,6000,size=mixed[:,:,spec['selection_draws']:].shape)
    b=outcomes(dict(d,outcomes=mixed),spec)
    for arm in a:
        np.testing.assert_array_equal(a[arm]['selected'],b[arm]['selected'])
    indices=[]
    for group in GROUPS:
        pool=np.flatnonzero(d['group']==group)
        indices.extend(rng.choice(pool,min(16,len(pool)),replace=False))
    jobs=[]
    for i in indices:
        seed,index=int(d['seed'][i]),int(d['idx'][i])
        moves=action_list(seed)
        root=Position(Monitor(seed),ObservationHistory(True))
        for move in moves[:index]:
            root.observe()
            root.env.step(move)
        assert root.env.frame==d['frame'][i] and root.env.points==d['points'][i]
        assert moves[index]==d['original'][i]
        stock=root.env.stock.copy()
        with np.load(OUT/'parts'/f"{d['part'][i]:03}.npz") as f:
            np.testing.assert_array_equal(root.observe(),f['state'][d['row'][i]])
        # Check the archived action sequence and timing decomposition with no intervention.
        original=root.env.clone()
        for move in moves[index:]:original.step(move)
        with np.load(SOURCE/'profiles'/f'{seed//2000*2000}.npz') as f:
            j=seed%2000
            assert (original.points,original.rice,original.nori,original.deliveries)==tuple(
                f[key][j] for key in ('score','rice_frames','nori_frames','delivered'))
        futures=np.random.default_rng([SEED,seed,index]).integers(1,2**62,size=DRAWS)
        for half in (0,1):
            j=int(rng.choice(np.flatnonzero(d['options'][i]>=0)))
            k=int(rng.integers(DRAWS//2)+half*DRAWS//2)
            p=root.fork(futures[k])
            tally=[0]*5
            apply_move(p,int(d['options'][i,j]),tally)
            jobs.append((root,p,tally,i,j,k))
        assert root.env.stock==stock
    live=jobs
    for _ in range(1200):
        live=[v for v in live if v[1].env.frame<END_FRAME]
        if not live:break
        moves=continuation_actions(net,[v[1] for v in live],'transformer')
        for job,move in zip(live,moves.tolist()):apply_move(job[1],move,job[2])
    mismatches=[]
    for root,p,tally,i,j,k in jobs:
        old,e=root.env,p.env
        assert e.frame==END_FRAME
        values=[e.points,*tally[:4],e.rice-old.rice,e.nori-old.nori,e.deliveries-old.deliveries,
                len(e.bonus)-len(old.bonus),10-e.fillets.count(-1),e.wrong-old.wrong]
        if not np.array_equal(values,d['outcomes'][i,j,k]):
            mismatches.append(dict(seed=int(d['seed'][i]),idx=int(d['idx'][i]),j=j,k=k,
                                   original=d['outcomes'][i,j,k].tolist(),replay=values))
    result=dict(model=sha(MODEL),roots=len(indices),branches=len(jobs),choice_split_verified=counts['roots'],
                mismatches=mismatches)
    if not args.preview:write(OUT/'checks.json',result)
    print(result)


if __name__=='__main__':
    main()
