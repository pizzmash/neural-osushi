"""Perfect-information policy search in the existing numerical environment only.

An edit at decision i means "take the k-th best *currently legal* action".
The blind arm commits these edits, never actions from a hypothetical order stream.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import random
import time
from pathlib import Path

import numpy as np
import torch

from fresh_trim_self import StudentInference
from offline_eval import freeze
from phase1_replay import Monitor, OUT as PH1, END_FRAME, sha, read, write
from search_core import Position
from token_state import ObservationHistory

OUT = PH1.parent/'oracle'
MODEL = PH1.parent/'phase4/candidate.pt'
DIGEST = '0b022ec5f8c33dc8ac5c3090d468c88b00c94757f0738255e496f341fbe81dfe'
WIDTH, BLOCK, PART, SALT = 16, 24, 24, 923571
COHORT = {'pilot': (317100000, 24), 'test': (317200000, 384)}


def init():
    global net
    torch.set_num_threads(1)
    assert sha(MODEL) == read(MODEL.parent/'result.json')['sha256'] == DIGEST
    net = StudentInference(MODEL)


def start(seed):
    return Position(Monitor(int(seed)), ObservationHistory(True))


def clone(p):
    # Copy the stream, not the outcomes. Each branch calls the original generator
    # with its own active plates, even after two completion orders diverge.
    rng = random.Random(0)
    rng.setstate(p.env.rng.getstate())
    return p.with_rng(rng)


def edits(offset, stage, sweep, old):
    # Independent of game RNG. Use the same proposal distribution in both arms.
    rng = np.random.default_rng([SALT, offset, stage, sweep])
    plans = [old.copy() for _ in range(WIDTH)]
    indices = rng.permutation(BLOCK)
    for j in range(1, WIDTH):
        n = 1 if j <= 10 else (2 if j <= 13 else 3)
        chosen = [indices[j-1], *rng.choice(BLOCK, n-1, replace=False)]
        for t in chosen:
            k = int(stage*BLOCK + t)
            r = 1 if j < 9 else int(rng.choice([1, 1, 1, 2, 2, 3, 5]))
            plans[j][k] = 0 if old.get(k, 0) == r else r
    return plans


def rollout(group, plans, depth, limit=None):
    global net
    log = [[] for _ in group]
    active = list(range(len(group)))
    i = depth
    while active and (limit is None or i < depth+limit):
        _, ids, z, _ = net.observe([group[k] for k in active])
        ranks = np.fromiter((plans[k].get(i, 0) for k in active), np.int64)
        pick = z.argmax(1)
        changed = np.flatnonzero(ranks)
        if len(changed):
            order = np.argsort(-z[changed], axis=1, kind='stable')
            rank = np.minimum(ranks[changed], (ids[changed] >= 0).sum(1)-1)
            pick[changed] = order[np.arange(len(order)),rank]
        moves = ids[np.arange(len(active)),pick].tolist()
        nxt = []
        for k,a in zip(active, moves):
            e = group[k].env
            e.step(a)
            log[k].append(a)
            if e.frame < END_FRAME:
                nxt.append(k)
        active = nxt
        i += 1
    return log


def commit(p, actions):
    for a in actions:
        p.observe()
        p.env.step(a)


def game(p, moves, plan):
    assert p.env.frame == END_FRAME
    return dict(score=p.env.points, actions=moves, edits=[[k,v] for k,v in sorted(plan.items()) if v and k<len(moves)])


def search(seeds, offset, blind=False, prior=None):
    # In the oracle, keep an actual feasible full suffix as the incumbent. This
    # also protects ties against tiny batch-dependent changes of greedy logits.
    live = {j:start(seed) for j,seed in enumerate(seeds)}
    prefixes = [[] for _ in seeds]
    best = [None]*len(seeds) if prior is None else list(prior)
    baseline = [None]*len(seeds)
    audit = [[] for _ in seeds]
    stage = 0
    while live:
        depth = stage*BLOCK
        group, plans = [], []
        for j,p in live.items():
            old = {} if best[j] is None else dict(best[j]['edits'])
            plans.extend(edits(offset+j,stage,int(prior is not None),old))
            if blind:
                # This arm never reads the actual future at plan selection.
                hypothetical = (1<<50) + SALT + 10000*(offset+j)+stage
                group.extend(p.fork(hypothetical) for _ in range(WIDTH))
            else:
                group.extend(clone(p) for _ in range(WIDTH))
        logs = rollout(group,plans,depth)
        selected = []
        for row,(j,p) in enumerate(live.items()):
            base = row*WIDTH
            scores = [q.env.points for q in group[base:base+WIDTH]]
            k = base + int(np.argmax(scores))
            if stage == 0 and not blind and prior is None:
                baseline[j] = game(group[base],logs[base],{})
            if blind:
                selected.append(plans[k])
            else:
                if best[j] is None or group[k].env.points > best[j]['score']:
                    best[j] = game(group[k],prefixes[j]+logs[k],plans[k])
                actions = best[j]['actions'][depth:depth+BLOCK]
                assert actions
                commit(p,actions)
                prefixes[j].extend(actions)
            audit[j].append([depth,scores[0],max(scores[:4]),max(scores),k-base,
                             None if blind else best[j]['score']])
        if blind:
            actual = rollout(list(live.values()),selected,depth,BLOCK)
            for j,moves in zip(live,actual):
                prefixes[j].extend(moves)
        for j,p in list(live.items()):
            if p.env.frame == END_FRAME:
                if blind:
                    best[j] = game(p,prefixes[j],{})
                assert best[j]['actions'] == prefixes[j] and p.env.points == best[j]['score']
                del live[j]
        stage += 1
    return best, baseline, audit


def part(job):
    name,offset = job
    first,n = COHORT[name]
    root = OUT/name
    path = root/f'part-{offset:04d}.json'
    if path.exists():
        return read(path)['summary']
    seeds = list(range(first+offset,first+min(offset+PART,n)))
    t0 = time.monotonic()
    begin = net.states
    one,base,a = search(seeds,offset)
    t1 = time.monotonic()
    middle = net.states
    blind,_,b = search(seeds,offset,blind=True)
    t2 = time.monotonic()
    last = net.states
    two,_,c = search(seeds,offset,prior=one)
    t3 = time.monotonic()
    rows = [dict(seed=s,base=base[i],blind=blind[i],oracle=one[i],refined=two[i],
                 stages=dict(blind=b[i],oracle=a[i],refined=c[i])) for i,s in enumerate(seeds)]
    summary = dict(offset=offset,n=len(rows),seconds=[t1-t0,t2-t1,t3-t2],
                   states=[middle-begin,last-middle,net.states-last],
                   means={k:float(np.mean([r[k]['score'] for r in rows]))
                          for k in ('base','blind','oracle','refined')})
    write(path,dict(summary=summary,rows=rows))
    return summary


def run(name,workers):
    first,n = COHORT[name]
    root = OUT/name
    spec = dict(first=first,n=n,block=BLOCK,width=WIDTH,part=PART,salt=SALT,
                model=DIGEST,source=sha(Path(__file__)),environment=sha(Path(__file__).with_name('planning_env.py')),
                parameters=sha(PH1.parent.parent/'planning-parameters.json'),
                primary='refined minus base, all paired episodes',
                control='oracle minus blind, same width and block length, one hypothetical future per block',
                score='terminal credited points, strict improvements, no intermediate rewards')
    freeze(root/'protocol.json',spec)
    t0 = time.monotonic()
    jobs = [(name,i) for i in range(0,n,PART) if not (root/f'part-{i:04d}.json').exists()]
    if not jobs:
        print('All parts already exist')
        return
    with ProcessPoolExecutor(min(workers,len(jobs)),mp_context=mp.get_context('spawn'),initializer=init) as pool:
        for f in as_completed([pool.submit(part,j) for j in jobs]):
            print(round(time.monotonic()-t0,1), f.result(),flush=True)
    write(root/f'timing-{jobs[0][1]:04d}.json',
          dict(wall=time.monotonic()-t0,parts=[o for _,o in jobs],workers=min(workers,len(jobs))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('name',choices=list(COHORT))
    parser.add_argument('--workers',type=int,default=6)
    args = parser.parse_args()
    run(args.name,args.workers)
