"""Recompute selection from the screen only, then replay on a different batch layout."""
import argparse
import numpy as np
import phase3_search as search
from phase1_replay import read, sha, write
from phase3_report import load, GROUPS, OUT


def main(preview):
    d,spec,stats=load(preview)
    assert spec['model']==sha(search.MODEL)
    rng=np.random.default_rng(3919842)
    for i,code in enumerate(d['codes']):
        n=int((code[:,0]>=0).sum())
        opts=[int(a) for a,m in code[:n] if m==0]
        reconstructed=search.extend(opts,d['screen'][i,:len(opts)])
        np.testing.assert_array_equal(reconstructed,code[:n])
        chosen=search.pick(opts,d['screen'][i],n)
        np.testing.assert_array_equal(chosen,d['selected'][i])
        item={k:int(d[k][i]) for k in ('idx','seed')}
        assert len(set(search.futures(item,True))|set(search.futures(item,False)))==spec['test']+spec['screen']
    sample=[]
    for g in GROUPS:
        pool=np.flatnonzero(d['group']==g)
        sample.extend(rng.choice(pool,min(2,len(pool)),replace=False))
    search.init()
    roots=[]
    plans=[]
    for i in sample:
        # Event labels, observed future actions and original test returns are excluded.
        p,row=search.root(dict(seed=int(d['seed'][i]),idx=int(d['idx'][i]),group='audit'))
        assert p.env.frame==d['frame'][i]
        with np.load(OUT/'parts'/f"{d['part'][i]:03}.npz") as f:
            np.testing.assert_array_equal(f['state'][d['offset'][i]],row['state'])
        roots.append((p,row))
        plans.append([tuple(map(int,v)) for v in d['codes'][i,d['selected'][i]]])
    y,paths,steps=search.rollout(roots,plans,True,233)
    np.testing.assert_array_equal(y[:,:4],d['held'][sample])
    np.testing.assert_array_equal(paths[:,:4],d['trace'][sample])
    result=dict(model=spec['model'],verified_choices=len(d['seed']),distinct_draws=spec['test']+spec['screen'],
                replayed_roots=len(sample),replayed_paths=len(sample)*4*spec['test'],
                replayed_decisions=steps,metrics=len(spec['metrics']),mismatches=0)
    if not preview:write(OUT/'checks.json',result)
    print(result)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--preview',action='store_true')
    main(parser.parse_args().preview)
