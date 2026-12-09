"""Replay recorded prefixes to measure completions on the first two and third servings."""
import multiprocessing as mp
import random
import numpy as np

from phase1_report import action_list
from phase1_replay import Monitor, RICE, read, write, END_FRAME
from phase3_report import OUT, load


class ServiceLog(Monitor):
    def record(self,kind,item):
        super().record(kind,item)
        if kind=='placed' and hasattr(self,'trace') and len(self.trace)<3:
            plate,fish=item
            self.trace.append((plate,fish,int(len(self.given[plate])==3)))


def replay(job):
    seed,idx,frame,paths,stored,salt=job
    base=ServiceLog(seed)
    for a in action_list(seed)[:idx]:base.step(a)
    assert base.frame==frame and base.stock[RICE]==3 and not base.refilling[RICE]
    draws=paths.shape[1]
    rng=np.random.default_rng([salt,seed,idx,1])
    results=np.full((*paths.shape[:2],7),np.nan)
    for j,future in enumerate(rng.integers(1,2**62,size=draws)):
        reference=None
        for k,seq in enumerate(paths[:,j]):
            e=base.clone()
            e.rng=random.Random(int(future))
            e.trace=[]
            for a in seq:
                if a<0:break
                e.step(int(a))
                if len(e.trace)==3:break
            if k==0:reference=e.trace
            if len(e.trace)!=3 or len(reference)!=3:continue
            assert stored[k,j,10]==1 and e.trace[2][2]==stored[k,j,11]
            assert int(e.trace[2][1] in (3,4))==stored[k,j,15]
            c=[t[2] for t in e.trace]
            results[k,j]=(sum(c[:2]),c[2],sum(c),float(e.trace[:2]!=reference[:2]),
                          float(any(c[:2])),(e.placed[-1]-frame)/60,
                          sum(t[1] in (3,4) for t in e.trace[:2]))
    return results


def main():
    d,spec,_=load()
    groups=['last_early','last_late','last_control','rice','loop_empty']
    idx=np.flatnonzero(np.isin(d['group'],groups))
    jobs=[(int(d['seed'][i]),int(d['idx'][i]),int(d['frame'][i]),d['trace'][i],
           d['held'][i],spec['salt']) for i in idx]
    with mp.get_context('fork').Pool(5) as pool:
        y=np.stack(pool.map(replay,jobs,chunksize=6))
    cols=('first_two','third','total','different_pair','any_early','elapsed_s','early_wrap')
    out={}
    for group in groups:
        block=y[d['group'][idx]==group]
        valid=np.isfinite(block[:,:,:,0]).all(axis=1)
        v=block.transpose(0,2,1,3)[valid]
        out[group]=dict(complete=int(valid.sum()),total=int(valid.size),
            **{k:dict(zip(cols,v[:,i].mean(0).tolist())) for i,k in enumerate(spec['arms'])})
        print(group,int(valid.sum()),int(valid.size),np.round(v.mean(0)[:3,:4],3).tolist())
    write(OUT/'timing.json',out)


if __name__=='__main__':
    main()
