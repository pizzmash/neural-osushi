"""Paired greedy evaluation, pinned seed cohorts and immutable checkpoint caches."""
import time
import numpy as np
import torch
from phase4_data import OUT,MODEL,read,write,sha
from fresh_trim_train import Pool,saved
from train_tokens import make_agent
from search_core import atomic_npz
from offline_eval import freeze

BATCH=384
DEV=(211300000,1152)
SELECT=(211400000,3840)
TEST=(211500000,9216)
ARMS=['whole','local','focus']


def protocol():
    data=read(OUT/'data.json')
    assert sha(MODEL)==data['model']
    assert all(sha(OUT/(k+'.npz'))==data[k+'_sha'] for k in ('anchors','labels'))
    settings=dict(model=data['model'],parameters=98146,anchors=data['anchor_seeds'],
                  labels=data['labels_sha'],preserve=data['anchors_sha'],batch=BATCH,
                  dev=list(DEV),selection=list(SELECT),final=list(TEST),arms=ARMS,
                  selection_rule='Best development checkpoint per arm. Rank finalists by mean score on common selection seeds. Lock before final evaluation. No search.',
                  promotion='Require positive lower paired 95% bound with no wrong deliveries on final games. Keep parent available.')
    freeze(OUT/'protocol.json',settings)
    return settings


def pool():
    torch.set_num_threads(1)
    return Pool(BATCH,6,trim_decisions=True,preserve_parent=True)


def cache_path(model,cohort):
    return OUT/'games'/f'{sha(model)}-{cohort[0]}-{cohort[1]}.npz'


def evaluate(p,model,cohort):
    seed,n=cohort
    if cohort==TEST:
        lock=read(OUT/'selection.json')
        assert sha(model) in (lock['parent'],lock['sha256'])
    assert n%p.n==0
    dest=cache_path(model,cohort)
    meta=dest.with_suffix('.json')
    if not meta.exists():
        begin=time.monotonic()
        net=saved(model)
        assert sum(q.numel() for q in net.parameters())==98146
        agent=make_agent(net,'cuda','greedy',None,torch)
        rows=[]
        moves=[]
        for offset in range(0,n,p.n):
            history=[bytearray() for _ in range(p.n)]
            def record(s,x,a,groups):
                result=agent(s,x,a)
                chosen=a[np.arange(len(a)),result[0]]
                assert chosen.min()>=0
                for i,j in zip(groups.tolist(),chosen.tolist()):history[i].append(j)
                return result
            values,_=p.run(range(seed+offset,seed+offset+p.n),False,record,indexed=True)
            rows.append(values)
            moves.extend(history)
            if n>4000 and (offset+p.n)%1536==0:
                print('final',model.name,offset+p.n,n,round(time.monotonic()-begin,1),flush=True)
        atomic_npz(dest,seed=np.arange(seed,seed+n),metrics=np.concatenate(rows),names=p.metrics,
            actions=np.frombuffer(b''.join(moves),dtype=np.uint8),
            ptr=np.cumsum([0]+[len(m) for m in moves]))
        write(meta,dict(model=sha(model),sha=sha(dest),seconds=time.monotonic()-begin,n=n))
    assert read(meta)['sha']==sha(dest) and read(meta)['model']==sha(model)
    with np.load(dest) as f:
        assert np.array_equal(f['seed'],np.arange(seed,seed+n))
        assert f['ptr'][-1]==len(f['actions']) and np.all(np.diff(f['ptr'])>0)
        assert np.isfinite(f['metrics']).all()
        return dict(zip(f['names'],f['metrics'].T))


def interval(x):
    rng=np.random.default_rng(11873)
    samples=np.concatenate([x[rng.integers(len(x),size=(100,len(x)))].mean(1) for _ in range(60)])
    return np.quantile(samples,[.025,.975]).tolist()


def brief(data,base=None):
    score=data['score']
    row=dict(n=len(score),mean=float(score.mean()),minimum=int(score.min()),maximum=int(score.max()),
             p01=float(np.quantile(score,.01)),p05=float(np.quantile(score,.05)),
             wrong=int(data['wrong'].sum()),above8000=float((score>=8000).mean()),
             long_wait_rate=float((data['long_waits']>0).mean()),
             avg={k:float(v.mean()) for k,v in data.items()})
    if base is not None:
        d=score-base['score']
        row.update(delta=float(d.mean()),ci=interval(d),wins=int((d>0).sum()),ties=int((d==0).sum()),
                   losses=int((d<0).sum()))
    return row


if __name__=='__main__':
    protocol()
    p=pool()
    try:
        for cohort in (DEV,SELECT):
            print(cohort,brief(evaluate(p,MODEL,cohort))['mean'],flush=True)
    finally:p.close()
