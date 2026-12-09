"""Select distinct archived games, keeping post-hoc triggers out of search inputs."""
import multiprocessing as mp
from collections import Counter
import numpy as np

from phase1_replay import OUT as SOURCE, Monitor, RICE, END_FRAME, read, sha, write
from phase1_report import data, action_list
from last_rice_audit import ready

OUT = SOURCE.parent / 'phase3'
SALT = 6103782


def find(job):
    seed,moves,score,target = job
    e = Monitor(seed)
    starts = []
    last = []
    pending = None
    for i,a in enumerate(moves):
        rice = e.stock[RICE]
        if e.board < 0:
            pending = None
            if rice in (1,3) and not e.refilling[RICE] and a < 28:
                missed = rice==1 and len(e.given[a%4])<2 and any(
                    ready(e,k) and len(e.given[k%4])==2 for k in e.actions())
                pending = (rice,i,e.frame,missed)
        n = e.deliveries
        e.step(a)
        if e.deliveries > n and pending:
            stock,j,f,missed = pending
            assert e.stock[RICE] == stock-1
            if stock==3:
                starts.append((j,f))
            elif starts:
                last.append((starts[-1][0],starts[-1][1],j,f,missed))
            pending = None
    assert e.points==score and e.frame==END_FRAME
    if target is None:
        return seed,last
    g,i = target
    if g in ('rice','loop_empty'):
        ix = [j for j,f in starts if j<i]
        if not ix: return seed,None
        index = ix[-1]
    else:
        index = i-4
    return seed,(index,i) if index>=0 else None


def records(pool, targets, spec):
    by_file = {}
    for seed,target in targets.items():
        by_file.setdefault(seed//spec['part']*spec['part'],{})[seed]=target
    jobs = []
    for start,jobs_here in by_file.items():
        src = SOURCE/'games'/f'{start}.npz'
        with np.load(src) as f:
            moves,ptr = f['actions'].tobytes(),f['ptr']
            score=f['metrics'][:,list(f['names']).index('score')]
            for seed in jobs_here:
                j=seed-start
                jobs.append((seed,moves[ptr[j]:ptr[j+1]],int(score[j]),jobs_here[seed]))
    return dict(pool.map(find,jobs,chunksize=24))


def main():
    spec=read(SOURCE/'protocol.json')
    d=data(spec,spec['count'])
    rng=np.random.default_rng(SALT)
    prev={x['seed'] for x in read(SOURCE.parent/'phase2/sample.json')['groups']}
    seen=set()
    selected=[]
    def add(seed,g,idx,event):
        assert seed not in seen and 0<=idx<=event
        selected.append(dict(seed=int(seed),group=g,idx=int(idx),event=int(event),
                             previous=bool(seed in prev)))
        seen.add(seed)
    tasks={}
    for g,field,mask,n in [
        ('loop_full','loop_at',d['starts_no_rice']==0,24),
        ('nori','nori_at',d['nori_max']>=120,96),
        ('wait','wait_at',d['longest_wait']>=240,96),
        ('loop_empty','loop_at',d['starts_no_rice']==1,96),
        ('rice','rice_at',d['rice_frames']>=360,96)]:
        eligible=rng.permutation(np.flatnonzero(mask)).tolist()
        eligible.sort(key=lambda i:(int(d['seed'][i]) in prev, d['seed'][i]<97030000))
        for i in eligible:
            s=int(d['seed'][i])
            if s not in tasks and (s>=97020000 or g=='loop_full'):
                tasks[s]=(g,int(d[field][i])+int(field=='loop_at'))
                if sum(t[0]==g for t in tasks.values())>=n: break
    with mp.get_context('fork').Pool(6) as pool:
        for seed,pair in records(pool,tasks,spec).items():
            if pair is not None:
                add(seed,tasks[seed][0],*pair)
        sample={s:None for s in range(97020000,97030000) if s not in seen and s not in prev}
        archive=records(pool,sample,spec)
    # Reserve an unconditional control BEFORE sampling the cases.
    for s in rng.permutation(list(archive))[:128].tolist():
        rows=archive[s]
        idx,_,event,_,_=rows[int(rng.integers(len(rows)))]
        add(s,'last_control',idx,event)
    for late,n in [(True,192),(False,144)]:
        for s in rng.permutation(list(archive)).tolist():
            if s in seen:continue
            choices=[r for r in archive[s] if r[4] and (r[3]>=END_FRAME-1800)==late]
            if not choices:continue
            idx,_,event,_,_=choices[int(rng.integers(len(choices)))]
            add(s,'last_late' if late else 'last_early',idx,event)
            n-=1
            if not n:break
        assert n==0
    for s in rng.permutation(range(97030000,97100000)).tolist():
        if s in seen or s in prev: continue
        i=s-spec['first']
        idx=int(rng.integers(d['decisions'][i]))
        add(s,'random',idx,idx)
        if sum(x['group']=='random' for x in selected)==96:break
    rng.shuffle(selected)
    print(Counter(x['group'] for x in selected),Counter(x['group'] for x in selected if x['previous']))
    obj=dict(salt=SALT,model=spec['model'],source=sha(SOURCE/'protocol.json'),rows=selected)
    if (OUT/'sample.json').exists():assert read(OUT/'sample.json')==obj
    else:write(OUT/'sample.json',obj)
    extra=extras(d,spec,selected,prev)
    if (OUT/'extra.json').exists():assert read(OUT/'extra.json')==extra
    else:write(OUT/'extra.json',extra)


def extras(d,spec,selected,prev):
    rng=np.random.default_rng(SALT+1)
    seen=prev | {r['seed'] for r in selected}
    rows=[]
    for group,mask in [('late_bonus',d['gain']>0),('gap',d['gap']>=300),('tail',d['tail'])]:
        for i in rng.permutation(np.flatnonzero(mask)).tolist():
            s=int(d['seed'][i])
            if s in seen or s<97030000:continue
            if group=='gap':
                other='trajectory' if d['trajectory'][i]>d['expanded_mc'][i] else 'expanded_mc'
                a,b=action_list(s),action_list(s,other)
                at=next((j for j,(x,y) in enumerate(zip(a,b)) if x!=y),None)
                if at is None:continue
                start=at
            elif group=='late_bonus':
                at=int(d['decision'][i])
                start=max(0,at-4)
            else:
                at=int(d['late_at'][i])
                start=max(0,at-12)
            rows.append(dict(seed=s,idx=start,event=at,group=group,previous=False))
            seen.add(s)
            if sum(r['group']==group for r in rows)>=64:break
    print(Counter(r['group'] for r in rows))
    return rows


if __name__=='__main__':
    main()
