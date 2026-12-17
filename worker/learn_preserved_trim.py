"""Fit paired advantages, check whole episodes, and keep the exact parent as a candidate."""
import argparse
import json
import numpy as np
from planning_env import OUT
from token_rollout import Pool, BASE
from train_tokens import write
from full_trim_ppo import evaluate, PARENT, PARENT_HASH, digest
from search_report import pair, stats

RUN=OUT/'preserved-trim'
DEV,SELECT,TEST=53000000,54000000,55000000


def records(paths):
    chunks=[]
    roots=0
    work=0
    for path in paths:
        with np.load(path) as d:
            n=len(d['y'])
            raw=d['x'][:,64:-1]
            if raw.shape!=(n,69):
                raise ValueError(f'Unexpected branch observation layout in {path}')
            chunks.append(dict(x=raw,y=d['y'],kind=d['kind'],
                               key=d['cluster']+roots,w=d['support'],
                               game=d['game_ids'] if 'game_ids' in d else np.full(n,-1)))
            roots+=int(d['cluster'].max())+1
            work+=int(d['terminal_branches'])
    return {k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]},work


def fit_trees(split,cal,kind,cal_games=None):
    from sklearn.tree import DecisionTreeRegressor
    from preserved_policy import GainTrees,TREES,DEPTH
    net=GainTrees()
    a=np.flatnonzero(split['kind']==kind)
    b=np.flatnonzero(cal['kind']==kind)
    if cal_games is not None:
        b=b[np.isin(cal['game'][b],cal_games)]
    if not len(b):
        raise ValueError('No independent calibration games')
    for tree in range(TREES):
        rng=np.random.default_rng(7305+tree)
        ids=rng.choice(a,int(.85*len(a)),replace=False)
        reg=DecisionTreeRegressor(max_depth=DEPTH,min_samples_leaf=30,max_features=.75,random_state=tree)
        reg.fit(split['x'][ids],split['y'][ids],sample_weight=split['w'][ids])
        def fill(source,node,depth,visits,inherited):
            games=cal['game'][visits]
            unique,inverse=np.unique(games,return_inverse=True)
            if len(unique)>=5:
                y,w=cal['y'][visits],cal['w'][visits]
                mean=np.average(y,weights=w)
                residual=np.bincount(inverse,weights=w*(y-mean))
                error=np.linalg.norm(residual)/w.sum()*(len(unique)/(len(unique)-1))**.5
            else:
                mean,error=inherited
            net.mean[tree,node]=float(mean)
            net.error[tree,node]=float(error)
            if depth==DEPTH:
                return
            left,right=reg.tree_.children_left[source],reg.tree_.children_right[source]
            if left==right:
                for j in (1,2):
                    fill(source,2*node+j,depth+1,visits,(mean,error))
                return
            col=int(reg.tree_.feature[source])
            threshold=float(np.float32(reg.tree_.threshold[source]))
            net.column[tree,node]=col
            net.threshold[tree,node]=threshold
            mask=cal['x'][visits,col]<=threshold
            fill(left,2*node+1,depth+1,visits[mask],(mean,error))
            fill(right,2*node+2,depth+1,visits[~mask],(mean,error))
        fill(0,0,0,b,(-1000.,0.))
    return net


def adjust_menu(data,board_estimates):
    # Recorded menu advantage assumed leave. Where the downstream policy cuts,
    # substitute the paired cut return for the SAME draw/observed board group.
    out=dict(data,y=data['y'].copy())
    for key in np.unique(data['key'][data['kind']==1]):
        menu=(data['key']==key)&(data['kind']==1)
        board=(data['key']==key)&(data['kind']==0)
        diff=np.average(data['y'][board]*(board_estimates[board]<=0),weights=data['w'][board])
        out['y'][menu]-=diff
    return out


def fit():
    import torch
    from preserved_policy import PreservedPolicy
    old=OUT/'trim-v1/round2'
    split,old_work=records([old/n for n in ('conditional-0.npz','conditional-1.npz','rollouts-2.npz','rollouts-3.npz')])
    cal,new_work=records([RUN/f'rollouts-{i}.npz' for i in range(2)])
    if digest(PARENT)!=PARENT_HASH:
        raise ValueError('Frozen reference changed')
    net=PreservedPolicy(np.loadtxt(BASE,delimiter=','))
    original=torch.load(PARENT,map_location='cpu')['state']
    missing,extra=net.load_state_dict(original,strict=False)
    assert not extra and all(k.startswith(('board_gain.','menu_gain.')) for k in missing)
    net.board_gain=fit_trees(split,cal,0)
    def predict(tree,data):
        return tree(torch.as_tensor(data['x']),1.).detach().numpy()
    groups=np.unique(cal['game'])
    predictions=np.empty(len(cal['y']))
    for fold in (0,1):
        held=groups[fold::2]
        tree=fit_trees(split,cal,0,np.setdiff1d(groups,held))
        mask=np.isin(cal['game'],held)
        predictions[mask]=tree(torch.as_tensor(cal['x'][mask]),1.).numpy()
    net.menu_gain=fit_trees(adjust_menu(split,predict(net.board_gain,split)),adjust_menu(cal,predictions),1)
    assert all(torch.equal(net.state_dict()[k],v) for k,v in original.items())
    ck=dict(arch='preserved-trajectory',forecast=False,state=net.state_dict(),parent_sha256=PARENT_HASH,
            settings=dict(mode='off',penalty=1.,margin=0.))
    torch.save(ck,RUN/'fallback.pt')
    write(RUN/'training.json',dict(split_branches=old_work,calibration_branches=new_work,
          calibration_games=len(groups),split_roots=len(np.unique(split['key'])),
          calibration_roots=len(np.unique(cal['key'])),preserved_tensors=len(original)))
    return ck


def assess(pool):
    import torch
    from preserved_policy import PreservedPolicy
    ck=fit()
    net=PreservedPolicy(np.loadtxt(BASE,delimiter=',')).cuda().eval()
    net.load_state_dict(ck['state'])
    cases=[dict(mode=mode,penalty=penalty,margin=0.) for mode in ('fresh','board','joint') for penalty in (0.,1.)]
    off=ck['settings']
    def run(config,seed,count):
        net.configure(**config)
        return evaluate(net,pool,seed,count)
    base=run(off,DEV,512)
    dev=[]
    for cfg in cases:
        data=run(cfg,DEV,512)
        dev.append(dict(settings=cfg,paired=pair(data,base),
                        fresh_returns=int(sum(r['fresh_returns'] for r in data)),
                        reentry_returns=int(sum(r['reentry_returns'] for r in data))))
    write(RUN/'dev.json',dev)
    # Keep both a board-only and a proactive menu challenger through screening.
    shortlist=[max((r for r in dev if (r['settings']['mode']=='joint')==joint),
                   key=lambda r:r['paired']['delta'])['settings'] for joint in (False,True)]
    base=run(off,SELECT,1024)
    selection=[dict(settings=c,paired=pair(run(c,SELECT,1024),base)) for c in shortlist]
    challenger=max(selection,key=lambda r:r['paired']['delta'])
    torch.save(dict(ck,settings=challenger['settings']),RUN/'challenger.pt')
    write(RUN/'selection.json',dict(seed=SELECT,count=1024,candidates=selection,challenger=challenger,
          rule='Promote only if lower paired 95% bounds on both selection and final exceed zero.'))
    print('Challenger',challenger,flush=True)
    base=run(off,TEST,2048)
    data=run(challenger['settings'],TEST,2048)
    delta=pair(data,base)
    promote=min(delta['ci'][0],challenger['paired']['ci'][0])>0
    winner='challenger.pt' if promote else 'fallback.pt'
    for label,rows in [('base',base),('challenger',data)]:
        write(RUN/f'test-{label}.json',rows)
    def summarize(rows):
        return dict(**stats(rows),wrong=int(sum(r['wrong'] for r in rows)),
                    fresh_returns=int(sum(r['fresh_returns'] for r in rows)),
                    reentry_returns=int(sum(r['reentry_returns'] for r in rows)),
                    max_reentry_returns=int(max(r['reentry_returns'] for r in rows)))
    write(RUN/'result.json',dict(seed=TEST,count=len(data),parent=summarize(base),challenger=summarize(data),
                                 paired=delta,release=winner,sha256=digest(RUN/winner)))
    print('Final',delta,winner,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=('collect','train'))
    p.add_argument('--shard',type=int,choices=(0,1),default=0)
    args=p.parse_args()
    RUN.mkdir(exist_ok=True)
    if args.mode=='collect':
        from train_trim import collect,model
        guide=model()
        guide.cut_context=True
        collect(guide,args.shard,36,6,dest=RUN,seed_base=52000000,preserve_parent=True)
    else:
        pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
        try:
            import torch
            torch.set_num_threads(1)
            assess(pool)
        finally:
            pool.close()
