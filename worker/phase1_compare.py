"""Compare baselines on diagnostic cases and a separate outcome-independent sample."""
import argparse
import time

import numpy as np
import torch

from fresh_trim_train import Pool, saved, REF, REF_HASH, digest
from offline_eval import freeze
from phase1_replay import OUT, read, write, sha
from search_core import atomic_npz
from train_tokens import make_agent

PARENT=OUT.parent/'mc/best.pt'
RANDOM_SEED=67546
N_CONTROL=3000
BATCH=200


def controls(spec):
    seeds=np.arange(spec['first'],spec['first']+spec['count'])
    return np.random.default_rng(RANDOM_SEED).choice(seeds,N_CONTROL,replace=False)


def select(d,control):
    return ((d['score']<=7340) | (d['longest_wait']>=240) | (d['consecutive']>=5)
            | (d['nori_max']>=120) | (d['rice_max']>=360) | np.isin(d['seed'],control))


def compare(seeds,agents,pool):
    data={'seed':seeds}
    for name,agent in agents.items():
        metrics=[]
        traces=[]
        for left in range(0,len(seeds),BATCH):
            block=seeds[left:left+BATCH].tolist()
            history=[bytearray() for _ in range(BATCH)]
            def record(state,features,ids,groups):
                result=agent(state,features,ids)
                chosen=ids[np.arange(len(groups)),result[0]]
                if chosen.min()<0: raise ValueError('Invalid baseline move')
                for i,a in zip(groups.tolist(),chosen.tolist()):
                    history[i].append(a)
                return result
            stats,_=pool.run(block+[block[-1]]*(BATCH-len(block)),False,record,indexed=True)
            metrics.append(stats[:len(block)])
            traces.extend(history[:len(block)])
        data[name]=np.concatenate(metrics)
        data[name+'_ptr']=np.cumsum([0]+[len(a) for a in traces])
        data[name+'_actions']=np.frombuffer(b''.join(traces),dtype=np.uint8)
    data['names']=pool.metrics
    return data


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--follow',action='store_true')
    args=p.parse_args()
    spec=read(OUT/'protocol.json')
    assert digest(PARENT)==read(OUT.parent/'mc/result.json')['sha256']
    assert digest(REF)==REF_HASH
    output=OUT/'comparisons'
    freeze(output/'design.json',dict(candidate=spec['model'],expanded_mc=digest(PARENT),
        trajectory=REF_HASH,random_seed=RANDOM_SEED,random_n=N_CONTROL,
        sample='Union of random controls, score <=7340, wait >=4s, >=5 consecutive empty visits, single nori wait >=2s or single rice wait >=6s',
        interpretation='Use the random sample alone for population estimates. All other cases are diagnostic.'))
    control=controls(spec)
    torch.set_num_threads(1)
    pool=Pool(BATCH,3,trim_decisions=True,preserve_parent=True)
    try:
        agents={k:make_agent(saved(path),'cuda','greedy',None,torch)
                for k,path in [('expanded_mc',PARENT),('trajectory',REF)]}
        first=spec['first']
        for start in range(first,first+spec['count'],10000):
            path=output/f'{start}.npz'
            deadline=time.monotonic()+240
            src=[OUT/'profiles'/f'{s}.npz' for s in range(start,start+10000,spec['part'])]
            while not all(p.with_suffix('.json').exists() for p in src):
                if not args.follow: return
                if time.monotonic()>deadline: raise TimeoutError(f'No profiles for {start}')
                time.sleep(5)
            hashes=[sha(p) for p in src]
            if path.with_suffix('.json').exists():
                meta=read(path.with_suffix('.json'))
                assert meta['sources']==hashes and meta['sha256']==sha(path)
                continue
            seeds=[]
            for f in src:
                with np.load(f) as d:
                    seeds.extend(d['seed'][select(d,control)])
            t=time.monotonic()
            data=compare(np.array(seeds),agents,pool)
            data['control']=np.isin(data['seed'],control)
            atomic_npz(path,**data)
            write(path.with_suffix('.json'),dict(sha256=sha(path),sources=hashes,count=len(seeds),
                  seconds=time.monotonic()-t,controls=int(data['control'].sum())))
            print(start,len(seeds),round(time.monotonic()-t,1),flush=True)
    finally:
        pool.close()


if __name__=='__main__':
    main()
