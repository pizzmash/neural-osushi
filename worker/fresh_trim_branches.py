"""Mine score-based imitation labels in expanded episodes without using trajectory."""
import numpy as np
from fresh_trim_train import RUN, GUIDE, GUIDE_HASH, digest, write
from planning_env import END_FRAME, PlanningEnv
from search_core import Position, atomic_npz
from token_state import ObservationHistory, pack
from trim_racing import Parent, Plan, sample


def collect():
    import time
    begin=time.monotonic()
    assert digest(GUIDE)==GUIDE_HASH
    if (RUN/'branches.npz').exists():
        raise FileExistsError(RUN/'branches.npz')
    guide=Parent(GUIDE)
    rng=np.random.default_rng(6138491)
    first=67700000
    positions=[]
    for seed in range(first,first+256):
        env=PlanningEnv(trim_decisions=True,first_cut_input_lock=True)
        env.reset(seed)
        positions.append(Position(env,ObservationHistory(True)))
    picked={}
    live=list(range(len(positions)))
    while live:
        _,ids,z,_=guide.observe([positions[i] for i in live])
        nxt=[]
        for i,a,logit in zip(live,ids,z):
            pos=positions[i]
            env=pos.env
            ordinary=int(a[logit.argmax()])
            choice=ordinary
            compare=None
            if env.first_cut_ticks is not None:
                kind='fresh' if env.visit_trim else 'reopen'
                compare=(Plan(33),Plan(32))
                choice=int(rng.choice((32,33)))
            elif env.board<0:
                choices=[28+f for f in (0,1) if not env.trimmed[f] and 28+f in a and 28+f!=ordinary]
                if choices:
                    kind='menu'
                    alt=int(rng.choice(choices))
                    compare=(Plan(ordinary),Plan(alt,True))
                    if rng.random()<.08:
                        choice=alt
            if compare is not None:
                key=i,kind,env.frame//5400
                seen,last=picked.get(key,(0,None))
                if rng.integers(seen+1)==0:
                    last=(pos.fork(0),compare)
                picked[key]=seen+1,last
            env.step(choice)
            if env.frame<END_FRAME:
                nxt.append(i)
        live=nxt
    data={k:[] for k in ('state','x','ids','ordinary','alternative','gain','se','kind','seed')}
    keys=list(picked)
    for at in range(0,len(keys),20):
        tasks=[]
        for key in keys[at:at+20]:
            p,plans=picked[key][1]
            tasks.append((p,plans,rng.integers(1,2**62,size=6)))
        tables=sample(guide,tasks,800)
        for key,(pos,plans,_),table in zip(keys[at:at+20],tasks,tables):
            moves,x=pos.env.candidates(44)
            x,ids=pack(x,moves)
            difference=table[1]-table[0]
            for k,v in dict(state=pos.observe(),x=x,ids=ids,
                  ordinary=moves.index(plans[0].action),alternative=moves.index(plans[1].action),
                  gain=np.float32(difference.mean()),se=np.float32(difference.std(ddof=1)/np.sqrt(6)),
                  kind=key[1],seed=first+key[0]).items():
                data[k].append(v)
    atomic_npz(RUN/'branches.npz',**{k:np.stack(v) for k,v in data.items()})
    write(RUN/'branches.json',dict(guide=GUIDE_HASH,seed=first,games=len(positions),roots=len(keys),
          paired_draws=6,terminal_branches=12*len(keys),seconds=time.monotonic()-begin,
          strata={kind:dict(n=data['kind'].count(kind),mean_advantage=float(np.mean(
                    np.asarray(data['gain'])[np.asarray(data['kind'])==kind]))) for kind in set(data['kind'])}))
    print('Complete',len(keys),'roots',flush=True)


if __name__=='__main__':
    RUN.mkdir(exist_ok=True)
    collect()
