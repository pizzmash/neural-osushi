"""Measure recovered online-search gain on the exact historical 1024 paired games."""
import numpy as np
from offline_eval import evaluate,read
from offline_preferences import OUT,SOURCE,ROOT,EXPECTED
from search_core import digest,publish
from search_report import pair


def compare():
    winner=read(OUT/'selection.json')['winner']
    old=read(SOURCE/'final/pure.json');search=read(SOURCE/'final/search.json')
    assert digest(ROOT/winner['model'])==winner['sha256']
    assert old['config']['sha256']==search['config']['sha256']==EXPECTED
    n=len(search['rows']);start=search['config']['first_seed']
    raw=evaluate(winner['name'],ROOT/winner['model'],'historical',start,n)['rows']
    before=old['rows'][:n];online=search['rows']
    seeds=[r['seed'] for r in online]
    assert [r['seed'] for r in before]==seeds==[r['seed'] for r in raw]
    a=np.array([r['score'] for r in before]);b=np.array([r['score'] for r in raw]);c=np.array([r['score'] for r in online])
    gap=c-a;gain=b-a;rng=np.random.default_rng(73432);ratios=[]
    for _ in range(100):
        ix=rng.integers(n,size=(100,n));sample=gap[ix].mean(1)
        if (sample<=0).any():raise ValueError('Historical gain not separated from zero')
        ratios.extend(gain[ix].mean(1)/sample)
    out=dict(n=n,first_seed=start,pure_mean=float(a.mean()),student_mean=float(b.mean()),online_mean=float(c.mean()),
             historical_gain=pair(online,before),distilled_gain=pair(raw,before),remaining=pair(online,raw),
             fraction=float(gain.mean()/gap.mean()),fraction_ci=np.quantile(ratios,[.025,.975]).tolist())
    publish(OUT/'captured-gain.json',out);print('Recovered fraction',out['fraction'],out['fraction_ci'])


if __name__=='__main__':compare()
