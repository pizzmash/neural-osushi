"""Frozen-policy discovery cohort. Collect greedy actions and existing episode metrics."""
import time
from pathlib import Path

import numpy as np
import torch

from fresh_trim_train import Pool, digest, saved
from offline_eval import freeze
from search_core import atomic_npz, publish
from search_report import read
from train_tokens import make_agent


ROOT = Path(__file__).resolve().parents[1]
STUDY = ROOT/'results/expanded-strategy'
OUT = STUDY/'phase1'
MODEL = STUDY/'paired/candidate.pt'
FIRST, COUNT, BATCH, PART = 97000000, 100000, 400, 2000


def verify(path, first, model_hash):
    meta = read(path.with_suffix('.json'))
    assert meta['model']==model_hash and meta['sha256']==digest(path)
    with np.load(path) as data:
        assert np.array_equal(data['seed'], np.arange(first, first+PART))
        assert data['metrics'].shape == (PART,len(data['names']))
        assert np.isfinite(data['metrics']).all()
        assert (np.diff(data['ptr'])>0).all() and data['ptr'][-1] == len(data['actions'])
        assert data['actions'].max()<=33
    return meta


def main():
    key = digest(MODEL)
    assert key == read(STUDY/'paired/result.json')['sha256']
    assert COUNT%PART==0 and PART%BATCH==0
    freeze(OUT/'protocol.json',dict(first=FIRST, count=COUNT, batch=BATCH, part=PART,
           policy='expanded-paired', model=key, selection='greedy, no search', trim_decisions=True,
           preserve_parent=True, cohort='diagnostics only, not a future final test',
           tail='lowest 1000 by score, break ties by seed, also report inclusive cutoff',
           thresholds=dict(wait_streak_s=2, repeated_returns=10, comparison_gap=300,
                           consecutive_empty_visits=3, late_window_s=10)))
    torch.set_num_threads(1)
    pool = Pool(BATCH,6,trim_decisions=True,preserve_parent=True)
    try:
        agent = make_agent(saved(MODEL),'cuda','greedy',None,torch)
        totals = []
        for start in range(FIRST,FIRST+COUNT,PART):
            path = OUT/'games'/f'{start}.npz'
            if not path.with_suffix('.json').exists():
                begin = time.monotonic()
                steps, measures = [], []
                for offset in range(0,PART,BATCH):
                    history = [bytearray() for _ in range(BATCH)]
                    def record(state, features, actions, groups):
                        response = agent(state,features,actions)
                        moves = actions[np.arange(len(groups)),response[0]]
                        if moves.min()<0:
                            raise ValueError('Invalid action')
                        for i,a in zip(groups.tolist(),moves.tolist()):
                            history[i].append(a)
                        return response
                    metrics,_ = pool.run(range(start+offset,start+offset+BATCH),False,record,indexed=True)
                    measures.append(metrics)
                    steps.extend(history)
                rows = np.concatenate(measures)
                moves = np.frombuffer(b''.join(steps),dtype=np.uint8)
                atomic_npz(path,seed=np.arange(start,start+PART),metrics=rows,names=pool.metrics,
                           ptr=np.cumsum([0]+[len(a) for a in steps]),actions=moves)
                publish(path.with_suffix('.json'),dict(model=key,sha256=digest(path),first=start,n=PART,
                        decisions=len(moves),seconds=time.monotonic()-begin,mean=rows[:,0].mean(),
                        low=int(rows[:,0].min()),high=int(rows[:,0].max())))
            meta = verify(path,start,key)
            totals.append(meta)
            seconds=sum(t['seconds'] for t in totals)
            publish(OUT/'progress.json',dict(completed=len(totals)*PART,seconds=seconds,
                    decisions=sum(t['decisions'] for t in totals),mean=np.mean([t['mean'] for t in totals]),
                    minimum=min(t['low'] for t in totals),maximum=max(t['high'] for t in totals),
                    per_second=len(totals)*PART/seconds,model=key))
            print(len(totals)*PART,round(seconds,1),meta['low'],meta['high'],flush=True)
        assert digest(MODEL)==key
    finally:
        pool.close()


if __name__=='__main__':
    main()
