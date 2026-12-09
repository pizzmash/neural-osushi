"""Collect scored action alternatives while playing the expanded environment with search."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import time

import numpy as np
from fresh_trim_self import StudentInference
from fresh_trim_train import RUN as FRESH, REF_HASH, digest
from offline_eval import freeze
from planning_env import END_FRAME, PlanningEnv
from search_core import Position, atomic_npz, branch_matrix, publish
from token_state import ObservationHistory, pack


ROOT = FRESH.parent / 'averaged-mc'
PARENT = FRESH / 'best.pt'
PARENT_HASH = '2cb71314baa32157a1995bdefdc64f848dea8db6bfdb5c2258f0b9aa072a1f64'
GAMES = 24
TRAIN = 73100000
DEV = 73300000
SELECT = 73400000
TEST = 73500000


def protocol():
    if digest(PARENT) != PARENT_HASH:
        raise ValueError('The averaged parent has changed')
    freeze(ROOT / 'protocol.json', dict(parent=PARENT_HASH, trajectory=REF_HASH, parameters=98146,
           training_first=TRAIN, games_per_shard=GAMES, development=[DEV,512],
           selection=[SELECT,1536], final=[TEST,4096], training_shards_max=32,
           screen='incumbent and up to four other legal actions, two common draws, eight decisions',
           confirm='incumbent and up to two surviving alternatives, independent draws; '
                   'six draws/28 decisions before the last 36 seconds, eight terminal draws thereafter',
           evaluation='greedy single forward pass; lock candidate by selection mean; '
                      'paired bootstrap against averaged parent and trajectory on untouched seeds'))


def save_rows(store, **fields):
    for name, value in fields.items():
        store[name].append(value)


def as_features(position, ids):
    actions, rows = position.env.candidates(44)
    x, check = pack(rows, actions)
    np.testing.assert_array_equal(ids, check)
    return x.astype(np.float16)


def search(net, roots, rng, late, *, terminal_finalists=False):
    # Keep both the incumbent and potentially overlooked legal alternatives in the screen.
    candidates = []
    for _, _, _, actions, logits, _ in roots:
        rank = np.argsort(-logits, kind='stable')[:np.count_nonzero(actions >= 0)]
        cols = list(rank[:5])
        if len(rank) > 5 and rng.random() < .55:
            cols[-1] = rng.choice(rank[4:])
        candidates.append(cols)
    opt, estimates, steps = branch_matrix(net, roots, 5, 2, 8, rng, False, candidates)
    shortlist = []
    for indices, values in zip(opt, estimates):
        valid = indices >= 0
        indices, values = indices[valid], values[valid]
        rank = np.argsort(-values[1:].mean(1), kind='stable')[:2]
        shortlist.append(indices[np.r_[0, 1+rank]])
    terminal = late or terminal_finalists
    opt, scores, followup = branch_matrix(net, roots, 3, 8 if terminal else 6,
                                           800 if terminal else 28, rng, False, shortlist)
    work = dict(screen=int(np.isfinite(estimates).sum()), confirm=int(np.isfinite(scores).sum()),
                decisions=steps+followup)
    return opt, scores, work


def collect_shard(index, *, root=ROOT, parent=PARENT, parent_hash=PARENT_HASH, first_seed=TRAIN,
                  terminal_finalists=False):
    import torch
    torch.set_num_threads(1)
    folder = root / 'search'
    path = folder / f'part-{index:03d}.npz'
    marker = path.with_suffix('.json')
    if marker.exists():
        info = json.loads(marker.read_text())
        if (info['parent'] != parent_hash or info['sha256'] != digest(path)
                or info['first'] != first_seed+GAMES*index
                or info.get('terminal_finalists',False) != terminal_finalists):
            raise ValueError(marker)
        return
    start = time.monotonic()
    if digest(parent) != parent_hash:
        raise ValueError(parent)
    net = StudentInference(parent)
    first = first_seed+GAMES*index
    rng = np.random.default_rng(first+17091)
    positions = []
    for seed in range(first,first+GAMES):
        env = PlanningEnv(trim_decisions=True)
        env.reset(seed)
        positions.append(Position(env,ObservationHistory(True)))
    closing = END_FRAME-36*60
    edges = np.r_[np.linspace(0,closing,9)[:-1],np.linspace(closing,END_FRAME,13)].astype(int)
    clocks = rng.integers(edges[:-1], edges[1:], size=(GAMES,len(edges)-1))
    used = np.zeros_like(clocks, dtype=bool)
    data, anchors = defaultdict(list), defaultdict(list)
    work = defaultdict(int)
    active = list(range(GAMES))
    while active:
        pending = []
        while active:
            states, actions, logits, values = net.observe([positions[i] for i in active])
            next_games = []
            for i,s,a,z,v in zip(active,states,actions,logits,values):
                p = positions[i]
                slot = np.searchsorted(edges, p.env.frame, side='right')-1
                if not used[i,slot] and p.env.frame>=clocks[i,slot] and a[1]>=0:
                    used[i,slot]=True
                    pending.append((i,p,s,a,z,v))
                    continue
                if a[1]>=0 and rng.random()<.18:
                    save_rows(anchors, anchor_state=s,anchor_x=as_features(p,a),anchor_ids=a,
                              anchor_logits=z,anchor_seed=first+i)
                p.env.step(int(a[z.argmax()]))
                if p.env.frame<END_FRAME:
                    next_games.append(i)
            active=next_games
        groups = [[r for r in pending if (r[1].env.frame>=closing)==late] for late in (False,True)]
        for late,roots in zip((False,True),groups):
            if not roots:
                continue
            options,values,counts=search(net,roots,rng,late,terminal_finalists=terminal_finalists)
            for key,n in counts.items():
                work[key]+=n
            for (i,p,s,a,z,_),opt,q in zip(roots,options,values):
                if list(a[a>=0]) != p.env.actions():
                    raise RuntimeError('Action set changed before applying the search decision')
                valid=opt>=0
                diff=q[valid]-q[:1]
                gap=diff.mean(1)-.65*diff.std(1,ddof=1)/np.sqrt(diff.shape[1])
                chosen=int(np.argmax(gap)) if gap.max()>4 else 0
                padded=np.full((3,8),np.nan,np.float32)
                padded[:,:q.shape[1]]=q
                save_rows(data,state=s,x=as_features(p,a),ids=a,logits=z,options=opt,returns=padded,
                          action=opt[chosen],seed=first+i,frame=p.env.frame,points=p.env.points,
                          first_slice=p.env.first_cut_ticks is not None)
                p.env.step(int(a[opt[chosen]]))
                if p.env.frame<END_FRAME:
                    active.append(i)
    scores=np.array([p.env.points for p in positions])
    final=scores[np.array(data['seed'])-first]-data['points']
    atomic_npz(path,remaining=final,**{k:np.stack(v) for source in (data,anchors) for k,v in source.items()})
    report=dict(parent=parent_hash,sha256=digest(path),index=index,first=first,games=GAMES,
                terminal_finalists=terminal_finalists,
                roots=len(final),anchors=len(anchors['anchor_seed']),changes=int(np.sum(
                    np.array(data['action'])!=np.stack(data['logits']).argmax(1))),
                first_slice=int(sum(data['first_slice'])),terminal=int(np.sum(np.asarray(data['frame'])>=closing)),
                scores=scores.tolist(),seconds=time.monotonic()-start,**work)
    publish(marker,report)
    print('Search',index,report['roots'],report['changes'],round(report['seconds'],1),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--start',type=int,default=0)
    parser.add_argument('--end',type=int,default=16)
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    if not 0<=args.start<args.end<=32:
        parser.error('Invalid shard range')
    protocol()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('fork')) as workers:
        list(workers.map(collect_shard,range(args.start,args.end)))
