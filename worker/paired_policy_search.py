"""Evaluate proposals from both policies on the same observed states and future draws."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import time

import numpy as np
import torch

from averaged_mc_data import save_rows
from expanded_strategy_study import RUN, REF
from fresh_trim_self import StudentInference
from fresh_trim_train import REF_HASH
from offline_eval import freeze
from planning_env import END_FRAME, PlanningEnv
from search_core import Position, atomic_npz, branch_matrix, digest, publish
from search_report import read
from token_state import ObservationHistory, pack


OUT = RUN/'paired'
PARENT = RUN/'mc/best.pt'
FIRST = 91000000
BATCH = 64
SHARDS = 64
DRAWS = 12
DEV, SELECT, TEST = 92000000, 93000000, 94000000


def protocol():
    parent = read(RUN/'mc/result.json')['sha256']
    assert digest(PARENT) == parent and digest(REF) == REF_HASH
    freeze(OUT/'protocol.json', dict(parent=parent, trajectory=REF_HASH, parameters=98146,
           first=FIRST, seeds_per_shard=BATCH, shards=SHARDS, draws=DRAWS,
           collection='Both policies play each seed. Sample at most one disagreement in each time band.',
           evaluation='Both proposed actions and a third legal alternative when possible. Continue with expanded-mc.',
           labels='Separate first six and last six future draws. Hold out every eighth shard from training.',
           development=[DEV,1024], selection=[SELECT,4096], test=[TEST,8192],
           selection_rule='Compare distinct development finalists on common selection seeds. Lock winner before test.'))
    return parent


def sample(first, student, other, rng):
    positions = []
    for _ in range(2):
        for seed in range(first,first+BATCH):
            env = PlanningEnv(trim_decisions=True)
            env.reset(seed)
            positions.append(Position(env, ObservationHistory(True)))
    live = list(range(len(positions)))
    selected, seen, anchors = {}, Counter(), defaultdict(list)
    previous = {}
    after_split = set()
    while live:
        group = [positions[i] for i in live]
        states = np.stack([p.observe() for p in group])
        x = np.empty((len(group),16,44),np.float32)
        ids = np.empty((len(group),16),np.int16)
        for j,p in enumerate(group):
            actions,features = p.env.candidates(44)
            x[j],ids[j] = pack(features,actions)
        logits, values = student.arrays(states,x,ids)
        teachers,_ = other.arrays(states,x,ids)
        following = []
        for j,i in enumerate(live):
            pos = positions[i]
            seed = first+i%BATCH
            a,b = int(logits[j].argmax()),int(teachers[j].argmax())
            second = i>=BATCH
            frame = pos.env.frame
            # Keep the previous and following ordinary decisions around a sampled split,
            # plus uniformly sampled agreements, as targets for the original policy.
            if a==b and ids[j,1]>=0 and (i in after_split or rng.random()<.04):
                save_rows(anchors,anchor_seed=seed,anchor_state=states[j],anchor_x=x[j],
                          anchor_ids=ids[j],anchor_logits=logits[j])
            after_split.discard(i)
            if a!=b:
                band = (frame>=3600)+(frame>=7200)+(frame>=9300)
                key = seed,band
                seen[key] += 1
                if rng.integers(seen[key])==0:
                    if i in previous:
                        s0,x0,ids0,z0 = previous[i]
                        save_rows(anchors,anchor_seed=seed,anchor_state=s0,anchor_x=x0,
                                  anchor_ids=ids0,anchor_logits=z0)
                    after_split.add(i)
                    options = [a,b]
                    for k in np.argsort(-logits[j],kind='stable'):
                        if ids[j,k]>=0 and k not in options:
                            options.append(int(k))
                            break
                    root = (seed,pos.fork(0),states[j].copy(),ids[j].copy(),logits[j].copy(),values[j])
                    selected[key] = (root,options,x[j].copy(),int(second))
            if a==b and ids[j,1]>=0:
                previous[i] = (states[j].copy(),x[j].copy(),ids[j].copy(),logits[j].copy())
            else:
                previous.pop(i,None)
            pos.env.step(int(ids[j,b if second else a]))
            if pos.env.frame < END_FRAME:
                following.append(i)
        live = following
    end_scores = np.array([p.env.points for p in positions]).reshape(2,BATCH)
    return sorted(selected.values(),key=lambda v:v[0][1].env.frame),anchors,end_scores,sum(seen.values())


def checked_shard(index, parent):
    path = OUT/'search'/f'part-{index:03}.npz'
    meta = read(path.with_suffix('.json'))
    if (meta['first'] != FIRST+index*BATCH or meta['parent']!=parent or
            meta['trajectory']!=REF_HASH or meta['draws']!=DRAWS or meta['sha256']!=digest(path)):
        raise ValueError(f'Incompatible shard {index}')
    return path,meta


def collect(index):
    torch.set_num_threads(1)
    parent = read(OUT/'protocol.json')['parent']
    path = OUT/'search'/f'part-{index:03}.npz'
    if path.with_suffix('.json').exists():
        checked_shard(index,parent)
        return
    first = FIRST+index*BATCH
    start = time.monotonic()
    assert digest(PARENT)==parent and digest(REF)==REF_HASH
    student, teacher = StudentInference(PARENT), StudentInference(REF)
    rng = np.random.default_rng(197864+index)
    entries, data, scores, disagreements = sample(first, student, teacher, rng)
    decisions = branches = 0
    for offset in range(0,len(entries),16):
        rows = entries[offset:offset+16]
        roots, choices, features, sources = zip(*rows)
        opts, returns, steps = branch_matrix(student,roots,3,DRAWS,800,rng,
                                             option_sets=choices)
        decisions += steps
        branches += int(np.isfinite(returns).sum())
        for root,x,source,opt,q in zip(roots,features,sources,opts,returns):
            seed,pos,state,ids,z,_ = root
            assert opt[0]==z.argmax() and opt[1]!=opt[0]
            assert np.isfinite(q[opt>=0]).all() and (q[opt>=0]%10==0).all()
            save_rows(data,seed=seed,source=source,frame=pos.env.frame,state=state,x=x,
                      ids=ids,logits=z,options=opt,returns=q)
    atomic_npz(path,**{k:np.stack(v) for k,v in data.items()},scores=scores)
    meta = dict(parent=parent,trajectory=REF_HASH,first=first,draws=DRAWS,sha256=digest(path),
                games=2*BATCH,disagreements=disagreements,roots=len(entries),branches=branches,
                decisions=decisions,anchors=len(data['anchor_seed']),seconds=time.monotonic()-start)
    publish(path.with_suffix('.json'),meta)
    print('Shard',index,'roots',len(entries),'branches',branches,'seconds',round(meta['seconds'],1),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--end',type=int,default=SHARDS)
    cli.add_argument('--workers',type=int,default=4)
    args = cli.parse_args()
    if not 1<=args.end<=SHARDS or not 1<=args.workers<=4:
        cli.error('Invalid shard or worker count')
    protocol()
    with ProcessPoolExecutor(args.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(collect,range(args.end)))
