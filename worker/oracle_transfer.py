"""Check the normal evaluator and retest the chosen plans under unseen futures."""
import time
from pathlib import Path
import numpy as np
import torch
import oracle_search as search
from phase1_replay import read, write, sha, HZ
from token_rollout import Pool
from train_tokens import make_agent
from fresh_trim_train import saved
from offline_eval import freeze

ROOT = search.OUT/'test'
N = 12


def verify(seeds):
    # Use the original phase 4 evaluator independently with no edited action.
    torch.set_num_threads(1)
    pool = Pool(len(seeds), 4, trim_decisions=True, preserve_parent=True)
    try:
        act = make_agent(saved(search.MODEL),'cuda','greedy',None,torch)
        moves = [[] for _ in seeds]
        def observe(s,x,a,groups):
            result = act(s,x,a)
            for i,j in zip(groups.tolist(),a[np.arange(len(a)),result[0]].tolist()):
                moves[i].append(j)
            return result
        values,_ = pool.run(seeds,False,observe,indexed=True)
        return [dict(score=int(score),actions=actions)
                for score,actions in zip(values[:,pool.metrics.index('score')],moves)]
    finally:
        pool.close()


def probe(rows):
    # Select once using the *original* stream. The other streams are only for
    # measurement, never for further selection. Pair all arms within each stream.
    group,plans,info = [],[],[]
    for r in rows:
        base,oracle = r['base'], r['refined']
        if base['actions'] == oracle['actions']:
            continue
        i = next(i for i,(x,y) in enumerate(zip(base['actions'],oracle['actions'])) if x!=y)
        p = search.start(r['seed'])
        search.commit(p,base['actions'][:i])
        task = dict(seed=r['seed'],index=i,seconds=p.env.frame/HZ,source=base['actions'][i],
                    target=oracle['actions'][i],gain=oracle['score']-base['score'])
        info.append(task)
        # Force just the first disagreement. Following edits are action ranks
        # evaluated afresh against the alternative future's observations.
        tail = {k-i-1:v for k,v in oracle['edits'] if k>i}
        for draw in range(N):
            fake = (1<<56)+r['seed']*128+draw
            for move,plan in [(task['source'],{}),(task['target'],{}),(task['target'],tail)]:
                q = p.fork(fake)
                search.commit(q,[move])
                group.append(q)
                plans.append(plan)
    active = [i for i,p in enumerate(group) if p.env.frame<search.END_FRAME]
    if active:
        search.rollout([group[i] for i in active],[plans[i] for i in active],0)
    scores = np.asarray([p.env.points for p in group]).reshape(len(info),N,3)
    for row,values in zip(info,scores):
        row['scores'] = values.tolist()
    return info


def main():
    first,n = search.COHORT['test']
    freeze(ROOT/'transfer-protocol.json',dict(streams=N,model=search.DIGEST,source=sha(Path(__file__)),
           paired=['greedy','first only','all selected ranks'],cluster='seed'))
    seeds = list(range(first,first+n))
    cache = ROOT/'regular.json'
    if not cache.exists():
        write(cache,verify(seeds))
    baseline = read(cache)
    print('normal reference',len(baseline),np.mean([r['score'] for r in baseline]),flush=True)
    search.init()
    t0 = time.monotonic()
    for offset in range(0,n,search.PART):
        path = ROOT/f'part-{offset:04d}.json'
        dest = ROOT/f'transfer-{offset:04d}.json'
        if not path.exists() or dest.exists():
            continue
        rows = read(path)['rows']
        results = []
        for i in range(0,len(rows),10):
            results.extend(probe(rows[i:i+10]))
        write(dest,dict(rows=results,source=sha(path)))
        print('transfer',offset,len(results),round(time.monotonic()-t0,1),flush=True)


if __name__ == '__main__':
    main()
