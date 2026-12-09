"""Separate refill-time activity from repeated exits and test late, immediately ready orders."""
import argparse
import multiprocessing as mp
import time

import numpy as np

from phase1_replay import OUT, Monitor, read, sha, write, RICE, NORI, HZ, END_FRAME


def investigate(job):
    seed,actions,loop,visits,wait_ix,late,final=job
    env=Monitor(seed)
    start_empty=end_empty=same_fish=can_prep=has_order=has_ready=-1
    best=0
    move=idx=frames=-1
    options_seen=0
    selected=[]
    for i,a in enumerate(actions):
        if i==loop:
            start_empty=int(not env.stock[RICE] or env.refilling[RICE])
        if loop<=i<loop+2*visits and (i-loop)%2==1:
            selected.append(env.board)
        if i==wait_ix:
            opts=env.actions()
            has_order=int(any(k<28 for k in opts))
            can_prep=int(any(28<=k<31 for k in opts))
            has_ready=int(env.stock[RICE]>0 and not env.refilling[RICE] and any(
                k<28 and (k//4>=3 or k//4 in env.fillets) and
                (k//4 not in (3,4) or env.stock[NORI] and not env.refilling[NORI]) for k in opts))
        if late>=0 and i>=late and env.board<0 and env.stock[RICE] and not env.refilling[RICE]:
            if not (a<28 and len(env.given[a%4])==2):
                for k in env.actions():
                    if k>=28 or len(env.given[k%4])!=2: continue
                    if k//4<3 and k//4 not in env.fillets: continue
                    if k//4 in (3,4) and (not env.stock[NORI] or env.refilling[NORI]): continue
                    options_seen+=1
                    # One alternative serving, no subsequent decisions. Only already visible
                    # orders qualify. Allow existing delayed credits to settle on both paths.
                    trial=env.clone()
                    trial.step(k)
                    trial.advance((END_FRAME-trial.frame)/HZ)
                    assert trial.frame==END_FRAME
                    gain=trial.points-final
                    if gain>best:
                        assert trial.deliveries==env.deliveries+1 and trial.wrong==env.wrong
                        best,idx,move,frames=gain,i,k,END_FRAME-env.frame
        env.step(a)
        if loop>=0 and i==loop+2*visits-1:
            end_empty=int(not env.stock[RICE] or env.refilling[RICE])
            same_fish=int(len(set(selected))==1)
        if late<0 and i>=max(loop+visits*2-1,wait_ix): break
    if late>=0:
        assert env.points==final and options_seen>0
    if loop>=0: assert len(selected)==visits and end_empty>=0
    return (seed,start_empty,end_empty,same_fish,can_prep,has_order,has_ready,
            options_seen,best,idx,move,frames)


KEYS='seed starts_no_rice ends_no_rice same_fish can_prep has_order has_ready tested gain decision action frames_left'.split()


def jobs(start):
    src=OUT/'profiles'/f'{start}.npz'
    with np.load(src) as f:
        d=dict(f)
    with np.load(OUT/'games'/src.name) as game:
        moves,ptr=game['actions'].tobytes(),game['ptr']
    tasks=[]
    mask=(d['consecutive']>=3)|(d['longest_wait']>=120)|(d['late_option']>=0)
    for i in np.flatnonzero(mask):
        loop=int(d['loop_at'][i]) if d['consecutive'][i]>=3 else -1
        wait=int(d['wait_at'][i]) if d['longest_wait'][i]>=120 else -1
        tasks.append((int(d['seed'][i]),moves[ptr[i]:ptr[i+1]],loop,
                      int(d['consecutive'][i]) if loop>=0 else 0,wait,
                      int(d['late_option'][i]),int(d['score'][i])))
    return tasks


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--follow',action='store_true')
    args=p.parse_args()
    spec=read(OUT/'protocol.json')
    with mp.get_context('fork').Pool(2) as pool:
        for start in range(spec['first'],spec['first']+spec['count'],spec['part']):
            src=OUT/'profiles'/f'{start}.npz'
            dest=OUT/'checks'/src.name
            end=time.monotonic()+160
            while not src.with_suffix('.json').exists():
                if not args.follow: return
                if time.monotonic()>end: raise TimeoutError('No completed profile')
                time.sleep(4)
            if dest.with_suffix('.json').exists():
                meta=read(dest.with_suffix('.json'))
                assert meta['sha256']==sha(dest) and meta['source']==sha(src)
                continue
            rows=pool.map(investigate,jobs(start),chunksize=20)
            data=dict(zip(KEYS,np.array(rows,dtype=np.int32).T))
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.with_suffix('.tmp').open('wb') as file:
                np.savez_compressed(file,**data)
            dest.with_suffix('.tmp').replace(dest)
            write(dest.with_suffix('.json'),dict(sha256=sha(dest),source=sha(src),n=len(rows)))
            print(start,len(rows),int((data['gain']>0).sum()),flush=True)


if __name__=='__main__':
    main()
