"""Recover publicly observable candidate features and executed choices without repeating search."""
import argparse
import json
import time
import numpy as np
from offline_preferences import SOURCE, OUT, STAGES
from search_core import CHAMPION, END_FRAME, Inference, ObservationHistory, PlanningEnv, Position, collect_positions, digest, atomic_npz, publish
from token_state import pack


def features(position, state, actions, stored, index):
    if not np.array_equal(state, stored['state'][index]) or not np.array_equal(actions, stored['ids'][index]):
        raise ValueError(f"Observation or legal actions diverged at {index}")
    ids, raw = position.env.candidates(44)
    x, a = pack(raw, ids)
    if not np.array_equal(a, actions):raise ValueError("Candidate rows misaligned")
    return x.astype(np.float16)


def replay(net, cfg, first, stored, end_scores):
    count = cfg['count']
    worlds=[]
    for seed in range(first,first+count):
        env=PlanningEnv();env.reset(seed);worlds.append(Position(env,ObservationHistory()))
    lookup = {(int(seed)-first,int(frame)):j for j,(seed,frame) in enumerate(zip(stored['seeds'],stored['frame']))}
    rng=np.random.default_rng(first+3137789)
    n=len(lookup)
    rows=np.empty((n,16,44),np.float16)
    executed=np.full(n,-1,np.int16)
    roots_seen=0
    live=list(range(count))
    while live:
        pending=[]
        while live:
            states,ids,logits,_=net.observe([worlds[i] for i in live])
            nxt=[]
            for j,i in enumerate(live):
                world=worlds[i];e=world.env
                k=lookup.get((i,e.frame))
                if k is not None:
                    if k!=roots_seen+len(pending):raise ValueError(f"Unexpected decision order {k} {roots_seen}")
                    rows[k]=features(world,states[j],ids[j],stored,k)
                    pending.append((i,k));continue
                e.step(int(ids[j,logits[j].argmax()]))
                if e.frame<END_FRAME:nxt.append(i)
            live=nxt
        # Historical branches used one RNG draw per root and sampled future.
        # Reuse the archived results. No simulated branches are needed here.
        if cfg.get("screen_width"):
            rng.integers(1,2**62,size=len(pending)*cfg['screen_draws'])
        rng.integers(1,2**62,size=len(pending)*cfg['draws'])
        for i,k in pending:
            valid=stored['options'][k]>=0
            q=stored['returns'][k,valid]
            diff=q-q[0]
            conservative=diff.mean(1)-.45*diff.std(1,ddof=1)/np.sqrt(cfg['draws'])
            best=int(conservative.argmax()) if conservative.max()>5 else 0
            use=best if rng.random()<cfg['follow'] else 0
            column=stored['options'][k,use]
            executed[k]=int(column)
            e=worlds[i].env
            if end_scores[i]-e.points!=stored['actual_return'][k]:
                raise ValueError("Score or realized return diverged")
            e.step(int(stored['ids'][k,column]))
            if e.frame<END_FRAME:live.append(i)
        roots_seen+=len(pending)
    if roots_seen!=n or [p.env.points for p in worlds]!=end_scores:raise ValueError("Incomplete trajectory replay")
    return rows,executed


def run(stages):
    weights=[CHAMPION,SOURCE/'round1-pair/best.pt',SOURCE/'round2-soft/best.pt',SOURCE/'round3-ranking/best.pt']
    by_hash={digest(w):w for w in weights}
    for name in stages:
        net=None;start=time.monotonic();total=0
        for marker in sorted((SOURCE/name).glob('shard-*.json')):
            info=json.loads(marker.read_text());cfg=info['config']
            dest=OUT/'features'/name/marker.with_suffix('.npz').name
            if dest.exists():
                with np.load(dest) as cached:
                    if str(cached['source'])!=info['sha256'] or len(cached['x'])!=info['roots']:raise ValueError(dest)
                total+=info['roots'];continue
            if net is None:net=Inference(by_hash[cfg['policy']])
            first=cfg['seed']+info['shard']*cfg['count']
            file=marker.with_suffix('.npz')
            if digest(file)!=info['sha256']:raise ValueError(file)
            with np.load(file) as archive:stored=dict(archive)
            if 'follow' in cfg:
                x,executed=replay(net,cfg,first,stored,info['behavior_scores'])
            else:
                roots=collect_positions(net,range(first,first+cfg['count']),first+(231119 if name=='round2' else 7300211),cfg.get('closing_fraction',0.))
                if len(roots)!=info['roots']:raise ValueError('Missing sample')
                x=np.stack([features(p,s,a,stored,k) for k,(i,p,s,a,_,_) in enumerate(roots)])
                if any(first+i!=stored['seeds'][k] or p.env.frame!=stored['frame'][k] for k,(i,p,*_) in enumerate(roots)):
                    raise ValueError('Wrong sample identity')
                executed=np.full(len(x),-1,np.int16)
            atomic_npz(dest,x=x,executed=executed,source=info['sha256'])
            total+=len(x)
        publish(OUT/'features'/name/'coverage.json',dict(stage=name,roots=total,seconds=time.monotonic()-start))
        print(name,total,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stages',nargs='+',choices=STAGES)
    run(parser.parse_args().stages)
