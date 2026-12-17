"""One policy-improvement step with the same continuation used to label its actions."""
import argparse
import numpy as np
from token_rollout import BASE,Pool
from learn_preserved_trim import RUN,fit_trees,records
from full_trim_ppo import evaluate,digest
from search_report import pair,stats
from train_tokens import write

DEST=RUN/'one-change'


def collect(shard):
    import torch
    from train_trim import model,feature,finish,inputs
    from preserved_policy import PreservedPolicy
    from trim_parity_audit import position
    from planning_env import END_FRAME
    ck=torch.load(RUN/'fallback.pt',map_location='cpu')
    guide=PreservedPolicy(np.loadtxt(BASE,delimiter=',')).cuda().eval()
    guide.load_state_dict(ck['state'])
    net=model()
    net.cut_context=True
    first=56500000+shard*1000
    rng=np.random.default_rng(first)
    picked={}
    with torch.inference_mode():
        for at in range(0,128,64):
            group=[position(first+i,True,True,True) for i in range(at,at+64)]
            live=list(range(len(group)))
            while live:
                s,x,ids=inputs([group[i] for i in live])
                z,_,entry=guide.components(s,x,ids)
                gain=guide.gains(s,x,ids,1.)[0].cpu().numpy()
                choices=ids.gather(1,z.argmax(1,keepdim=True)).flatten().tolist()
                for j,i in enumerate(live):
                    p=group[i]
                    if p.env.first_cut_ticks is not None:
                        key=(first+at+i,p.env.visit_trim,gain[j]>=-10)
                        n,root=picked.get(key,(0,None))
                        if rng.integers(n+1)==0:
                            root=p.fork(int(rng.integers(2**32)))
                        picked[key]=(n+1,root)
                        choices[j]=33
                    p.env.step(choices[j])
                live=[i for i in live if group[i].env.frame<END_FRAME]
    samples=[(key[0],root) for key,(_,root) in picked.items()]
    x=[];y=[];games=[]
    draws=8
    for at in range(0,len(samples),16):
        branches=[]
        for game,root in samples[at:at+16]:
            x.append(feature(net,root,32))
            games.append(game)
            for future in rng.integers(2**32,size=draws):
                for action in (33,32):
                    p=root.fork(int(future))
                    p.env.step(action)
                    branches.append(p)
        scores=np.array([r['score'] for r in finish(net,branches,'parent')]).reshape(-1,draws,2)
        y.extend((scores[:,:,1]-scores[:,:,0]).mean(1))
    n=len(x)
    np.savez_compressed(DEST/f'natural-{shard}.npz',x=x,y=y,game_ids=games,
            kind=np.zeros(n,int),cluster=np.arange(n),support=np.full(n,draws),
            terminal_branches=n*draws*2)
    print('natural entries',shard,n,'branches',n*draws*2,flush=True)


def train(pool):
    import torch
    from preserved_policy import PreservedPolicy
    ck=torch.load(RUN/'fallback.pt',map_location='cpu')
    net=PreservedPolicy(np.loadtxt(BASE,delimiter=','))
    net.load_state_dict(ck['state'])
    old_dir=RUN.parent/'trim-v1/round2'
    old,_=records([old_dir/n for n in ('conditional-0.npz','conditional-1.npz','rollouts-2.npz','rollouts-3.npz')])
    prior_cal,_=records([RUN/f'rollouts-{i}.npz' for i in range(2)])
    groups=[records([DEST/f'natural-{i}.npz']) for i in range(2)]
    # Each tree estimates leaf values on naturally visited games not used to
    # fit its splits. Earlier exploratory positions can still help choose splits.
    for fold in (0,1):
        split={k:np.concatenate((old[k],prior_cal[k],groups[fold][0][k])) for k in old}
        trees=fit_trees(split,groups[1-fold][0],0)
        for name,target in net.board_gain.named_buffers():
            target[fold::2].copy_(getattr(trees,name)[fold::2])
    write(DEST/'training.json',dict(natural_games=256,natural_roots=sum(len(g['y']) for g,_ in groups),
                                   extra_branches=sum(n for _,n in groups)))
    net.cuda().eval()
    off=dict(mode='off',penalty=1.,margin=0.)
    def run(settings,seed,n):
        net.configure(**settings)
        return evaluate(net,pool,seed,n)
    base=run(off,57000000,512)
    dev=[]
    for mode in ('once','fresh-once'):
        for penalty in (0.,1.):
            cfg=dict(mode=mode,penalty=penalty,margin=0.)
            rows=run(cfg,57000000,512)
            dev.append(dict(settings=cfg,paired=pair(rows,base)))
    write(DEST/'dev.json',dev)
    base=run(off,58000000,1024)
    selected=[]
    for mode in ('once','fresh-once'):
        cfg=max((r for r in dev if r['settings']['mode']==mode),key=lambda r:r['paired']['delta'])['settings']
        selected.append(dict(settings=cfg,paired=pair(run(cfg,58000000,1024),base)))
    best=max(selected,key=lambda r:r['paired']['delta'])
    ck=dict(ck,state=net.cpu().state_dict(),settings=best['settings'])
    torch.save(ck,DEST/'challenger.pt')
    net.cuda()
    write(DEST/'selection.json',dict(candidates=selected,chosen=best,seed=58000000,
        rule='Promote only if lower paired 95% bounds on both selection and final exceed zero.'))
    print('selected',best,flush=True)
    base=run(off,59000000,4096)
    trial=run(best['settings'],59000000,4096)
    delta=pair(trial,base)
    count=[int(r['fresh_returns']+r['reentry_returns']) for r in trial]
    assert max(count)<=1
    assert all(r['score']==b['score'] for r,b,n in zip(trial,base,count) if n==0)
    write(DEST/'test-base.json',base)
    write(DEST/'test-challenger.json',trial)
    promoted=min(best['paired']['ci'][0],delta['ci'][0])>0
    release='one-change/challenger.pt' if promoted else 'fallback.pt'
    write(DEST/'result.json',dict(parent=stats(base),challenger=stats(trial),paired=delta,
            changed_games=sum(count),unchanged_games=len(count)-sum(count),
            fresh_returns=int(sum(r['fresh_returns'] for r in trial)),
            reentry_returns=int(sum(r['reentry_returns'] for r in trial)),
            wrong=int(sum(r['wrong'] for r in trial)),seed=59000000,count=len(trial),promoted=promoted))
    write(RUN/'release.json',dict(model=release,sha256=digest(RUN/release)))
    print('final',delta,release,flush=True)


def confirm():
    """Re-evaluate promising individual states with independent future orders."""
    from scipy.stats import t
    from train_trim import model,choose,feature,finish
    from trim_parity_audit import position
    from planning_env import END_FRAME,REMAINING
    net=model()
    net.cut_context=True
    rng=np.random.default_rng(60135791)
    rows=[]
    for shard in (0,1):
        archive=np.load(DEST/f'natural-{shard}.npz')
        y,x=archive['y'],archive['x']
        for fresh in (True,False):
            eligible=np.flatnonzero((x[:,127]>0)==fresh)
            for i in eligible[np.argsort(-y[eligible],kind='stable')[:2]]:
                seed=int(archive['game_ids'][i])
                root=position(seed,True,True,True)
                while root.env.frame<END_FRAME:
                    if root.env.first_cut_ticks is not None and abs(REMAINING[root.env.frame]/180-x[i,108])<1e-6:
                        np.testing.assert_allclose(feature(net,root,32)[64:-1],x[i,64:-1],rtol=0,atol=1e-6)
                        break
                    root.env.step(choose(net,[root],'parent')[0])
                else:
                    raise RuntimeError(f'Could not reconstruct training state {seed}')
                differences=[]
                for _ in range(4):
                    forks=[]
                    for future in rng.integers(2**32,size=64):
                        for action in (33,32):
                            p=root.fork(int(future))
                            p.env.step(action)
                            forks.append(p)
                    scores=np.array([r['score'] for r in finish(net,forks,'parent')]).reshape(-1,2)
                    differences.extend(scores[:,1]-scores[:,0])
                d=np.asarray(differences)
                # Simultaneous, approximate two-sided intervals across eight selected roots.
                half=float(t.ppf(1-.05/(2*8),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d)))
                mean=float(d.mean())
                rows.append(dict(seed=seed,frame=root.env.frame,remaining_s=float(REMAINING[root.env.frame]),
                         fish=root.env.board,fresh=fresh,intent=root.env.intent,
                         rice=root.env.stock[7],rice_refilling=root.env.refilling[7],
                         ready_slices=root.env.fillets.count(root.env.board),initial_draws=8,
                         initial_mean=float(y[i]),new_draws=len(d),mean=mean,
                         simultaneous_ci=[mean-half,mean+half],wins=int((d>0).sum()),losses=int((d<0).sum())))
                write(DEST/'replication.json',dict(selection='top two gain estimates per shard and fresh/revisit stratum',
                           future_seed=60135791,planned_roots=8,rows=rows))
                print(seed,fresh,mean,half,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('collect','train','confirm'))
    p.add_argument('--shard',type=int,default=0,choices=(0,1))
    args=p.parse_args()
    DEST.mkdir(parents=True,exist_ok=True)
    if args.mode=='collect':
        collect(args.shard)
    elif args.mode=='confirm':
        confirm()
    else:
        pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
        try:
            import torch
            torch.set_num_threads(1)
            train(pool)
        finally:
            pool.close()
