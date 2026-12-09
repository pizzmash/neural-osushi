"""Replay the final paired games, counting real decisions instead of training labels."""
import multiprocessing as mp
import numpy as np
from phase1_replay import Monitor,END_FRAME, RICE, NORI, read, write, sha
from last_rice_audit import ready
from phase4_eval import OUT, TEST, MODEL, cache_path, interval
from search_core import atomic_npz


def replay(seed,moves,expected,change):
    e=Monitor(seed)
    streak=longest=loop=worst=full=empty=max_nori=0
    last=-3
    first=-1
    opportunities=[0,0]
    missed=[0,0]
    pending=None
    for i,a in enumerate(moves):
        f=e.frame
        if i==change:first=f
        nori=e.nori
        delivered=e.deliveries
        if e.board<0:
            pending=None
            if a<28 and e.stock[RICE]==1 and not e.refilling[RICE] and any(
                    ready(e,k) and len(e.given[k%4])==2 for k in e.actions()):
                pending=(int(f>=9000),int(len(e.given[a%4])<2))
        if a==32 and e.first_cut_ticks is not None and not e.visit_trim:
            loop=loop+1 if i==last+2 else 1
            worst=max(worst,loop)
            last=i
            if e.stock[RICE] and not e.refilling[RICE]:full+=1
            else:empty+=1
        e.step(a)
        if pending and e.deliveries>delivered:
            late,skip=pending
            opportunities[late]+=1
            missed[late]+=skip
            pending=None
        streak=streak+e.frame-f if a==31 else 0
        longest=max(longest,streak)
        max_nori=max(max_nori,e.nori-nori)
    assert e.frame==END_FRAME and not e.wrong and e.points==expected
    return dict(score=e.points,first=first,nori_s=e.nori/60,rice_s=e.rice/60,wait4=longest>=240,
                nori2=max_nori>=120,loops3=worst>=3,loops10=worst>=10,returns_ready=full,
                returns_refill=empty,unused=10-e.fillets.count(-1),refill_cuts=e.no_rice_cuts,
                late_bonus=sum(t>=10200 for t in e.bonus),opportunities=opportunities[0],
                missed=missed[0],late_opportunities=opportunities[1],late_missed=missed[1])


def pair(job):
    seed,a,b,score1,score2=job
    change=next((j for j,(left,right) in enumerate(zip(a,b)) if left!=right),-1)
    u=replay(seed,a,score1,change)
    if change==-1:
        assert a==b and score1==score2
        return u,u
    v=replay(seed,b,score2,change)
    assert u['first']==v['first']
    return u,v


def dataset(path):
    f=cache_path(path,TEST)
    assert sha(f)==read(f.with_suffix('.json'))['sha']
    with np.load(f) as data:
        b=data['actions'].tobytes()
        ptr=data['ptr']
        return [(b[l:r],int(score)) for l,r,score in zip(ptr,ptr[1:],data['metrics'][:,0])]


def main():
    report=read(OUT/'result.json')
    candidate=OUT/'candidate.pt'
    assert report['sha256']==sha(candidate) and report['parent']==sha(MODEL)
    jobs=[(TEST[0]+i,a,b,s,t) for i,((a,s),(b,t)) in enumerate(zip(dataset(MODEL),dataset(candidate)))]
    assert len(jobs)==TEST[1]
    with mp.get_context('fork').Pool(6) as pool:
        results=pool.map(pair,jobs,chunksize=24)
    summary={}
    columns={}
    for k in results[0][0]:
        if k=='first':continue
        x=np.asarray([[a[k],b[k]] for a,b in results],float)
        columns[k]=x
        d=x[:,1]-x[:,0]
        summary[k]=dict(parent=float(x[:,0].mean()),candidate=float(x[:,1].mean()),
                        delta=float(d.mean()),ci=interval(d),sums=x.sum(0).tolist())
    first=np.asarray([a['first'] for a,b in results])
    change=columns['score'][:,1]-columns['score'][:,0]
    groups={}
    for k,mask in [('same',first<0),('early',(first>=0)&(first<9000)),('late',first>=9000)]:
        groups[k]=dict(n=int(mask.sum()),net=float(change[mask].sum()),mean=float(change[mask].mean()) if mask.any() else None)
    atomic_npz(OUT/'behavior.npz',seed=np.arange(TEST[0],sum(TEST)),first=first,**columns)
    write(OUT/'behavior.json',dict(model=sha(candidate),metrics=summary,first_change=groups))
    print(groups)


if __name__=='__main__':
    main()
