"""Train and evaluate pre-first-slice decisions with paired terminal rollouts."""
import argparse
from collections import Counter
import os
import time
import random

import numpy as np
import torch
from planning_env import PlanningEnv, END_FRAME, OUT
from search_core import Position, publish, digest
from token_rollout import BASE
from token_state import ObservationHistory, pack
from trim_policy import TrimPolicy

DEST = OUT / 'trim-v1'
RICH = os.getenv('SUSHI_TRIM_ROUND','2')=='2'
if RICH:
    DEST = DEST / 'round2'
PARENT = OUT / 'offline-policy-v2/trajectory/best.pt'
HASH = 'd9957541b5a81057b3b8edb090a7c3a54fc4e99f575b07ea8a903bbe9bf651a3'


def model(path=None):
    if digest(PARENT) != HASH:
        raise ValueError('The reference trajectory checkpoint changed')
    torch.set_num_threads(1)
    net = TrimPolicy(np.loadtxt(BASE, delimiter=','),cut_context=RICH)
    if path:
        ck = torch.load(path, map_location='cpu')
        net.load_state_dict(ck['state'])
        net.margin = ck['margin']
        net.cut_context = ck.get('cut_context',False)
        net.fresh_margin=ck.get('fresh_margin')
        net.reentry_margin=ck.get('reentry_margin')
    else:
        weights = torch.load(PARENT, map_location='cpu')['state']
        missing, extra = net.load_state_dict(weights, strict=False)
        assert all(k.startswith('gain.') for k in missing) and not extra
    return net.cuda().eval()


def start(seed, enabled=True):
    e = PlanningEnv(trim_decisions=enabled)
    e.reset(seed)
    return Position(e, ObservationHistory())


def inputs(group):
    state = np.stack([p.observe() for p in group])
    rows, ids = zip(*(pack(x, a) for a,x in (p.env.candidates(44) for p in group)))
    return [torch.as_tensor(v,device='cuda') for v in (state,np.stack(rows),np.stack(ids))]


@torch.no_grad()
def choose(net, group, mode):
    st, x, a = inputs(group)
    if mode in ('parent','forced','legacy'):
        st[:,:,38:] = 0
        st[:,0,37] = 0
        from token_policy import Policy
        z,_ = Policy.forward(net,st,x,a)
    else:
        z,_ = net(st,x,a)
    chosen = a.gather(1,z.argmax(1,keepdim=True)).flatten().tolist()
    for i,p in enumerate(group):
        e = p.env
        if e.first_cut_ticks is not None and (mode in ('forced','parent') or
                                                mode=='ablate' and e.visit_trim):
            chosen[i] = 33
    return chosen


def finish(net, group, mode):
    stats = [Counter() for _ in group]
    live = [i for i,p in enumerate(group) if p.env.frame < END_FRAME]
    while live:
        actions = choose(net,[group[i] for i in live],mode)
        for i,a in zip(live,actions):
            e = group[i].env
            if e.first_cut_ticks is not None:
                stats[i]['entries'] += 1
                if a==32:
                    stats[i]['fresh_return' if e.visit_trim else 'reentry_return'] += 1
                    if e.visit_trim:
                        stats[i]['trim_during_rice_refill'] += int(e.refilling[7])
                        stats[i]['trim_cancelled_serve'] += int(e.intent is not None)
            e.step(a)
        live = [i for i in live if group[i].env.frame<END_FRAME]
    return [dict(score=p.env.points,wrong=p.env.wrong,**s) for p,s in zip(group,stats)]


def sample_roots(net,shard,games,rng,*,seed_base=None,preserve_parent=False):
    games_seed = (seed_base if seed_base is not None else (38000000 if RICH else 37000000))+shard*1000
    group = [start(games_seed+i) for i in range(games)]
    for p in group:
        p.history.preserve_parent=preserve_parent
    # Keep one candidate per elapsed-time stratum per game, sampling fresh,
    # reopened, and rice-refill opportunities. A menu decision is sampled even
    # when the reference chooses service, waiting, or another fish.
    samples = {}
    live = list(range(games))
    while live:
        acts = choose(net,[group[i] for i in live],'parent')
        for i,act in zip(live,acts):
            p = group[i]
            e = p.env
            if e.board < 0:
                for f in range(2):
                    if not e.stock[f] or -1 not in e.fillets:
                        continue
                    natural = act==28+f or (act<28 and act//4==f and f not in e.fillets)
                    relevant = natural or not e.trimmed[f]
                    if not relevant:
                        continue
                    stratum = (e.frame//2700, bool(e.refilling[7]), bool(e.trimmed[f]), natural)
                    key = i,stratum
                    seen, old = samples.get(key,(0,None))
                    if rng.integers(seen+1)==0:
                        old = p.fork(int(rng.integers(2**32))), act, (act if natural else 28+f)
                    samples[key] = seen+1,old
            e.step(act)
        live = [i for i in live if group[i].env.frame<END_FRAME]
    samples = [(*entry,games_seed+i) for (i,_),(_,entry) in samples.items()]
    rng.shuffle(samples)
    return samples


def collect(net, shard, games, draws, reuse=False, *, dest=DEST, seed_base=None, preserve_parent=False):
    rng = np.random.default_rng(36000000 + shard)
    samples = sample_roots(net,shard,games,rng,seed_base=seed_base,preserve_parent=preserve_parent)
    if reuse:
        # Early trials retained mean payoffs, with only the first decision's
        # observation. Recover those labels only where all draws show the same
        # orders when the board opens. Check feature identity before reuse.
        old = np.load(DEST/f'rollouts-{shard}.npz')
        if 'support' in old:
            print('Shard already stores labels per observed board state',flush=True)
            return
        keep=[]
        at=0
        for root,ordinary,enter,_ in samples:
            orders=set()
            for _ in range(draws):
                here=root.fork(int(rng.integers(2**32)))
                here.env.step(enter)
                if here.env.frame>=END_FRAME:
                    break
                if not orders:
                    np.testing.assert_allclose(old['x'][at],feature(net,here,32),atol=1e-5)
                orders.add(tuple(here.env.orders))
            if orders:
                size=1+int(enter in (28,29) and enter!=ordinary)
                if len(orders)==1:
                    keep.extend(range(at,at+size))
                at+=size
        assert at==len(old['x'])
        np.savez_compressed(DEST/f'conditional-{shard}.npz',
                **{k:old[k][keep] for k in ('x','y','kind','cluster')},
                support=np.full(len(keep),draws),roots=int(np.sum(old['kind'][keep]==0)),
                terminal_branches=int(np.sum(old['kind'][keep]==0))*draws*3,games=games,draws=draws)
        print('Recovered verified labels',len(keep),'of',at,flush=True)
        return
    features, labels, kinds, clusters, support, game_ids = [],[],[],[],[],[]
    terminal_branches = 0
    for at in range(0,len(samples),16):
        batch = samples[at:at+16]
        branches, records = [],[]
        for root,ordinary,enter,game_id in batch:
            conditional = {}
            menu = feature(net,root,enter) if enter in (28,29) and enter!=ordinary else None
            for _ in range(draws):
                future = int(rng.integers(2**32))
                ref = root.fork(future)
                ref.env.step(ordinary)
                here = root.fork(future)
                here.env.step(enter)
                if here.env.frame >= END_FRAME:
                    break
                if here.env.first_cut_ticks is None:
                    raise ValueError('Expected first-cut decision')
                # Capture observation history before the two actions diverge.
                board_key = tuple(here.env.orders)
                if board_key not in conditional:
                    conditional[board_key] = (feature(net,here,32),[])
                else:
                    here.observe()
                # Entry can open an order. Both continuations share the state
                # of the RNG *after* that transition.
                other_rng = random.Random()
                other_rng.setstate(here.env.rng.getstate())
                leave = here.with_rng(other_rng)
                here.env.step(33)
                leave.env.step(32)
                conditional[board_key][1].append(len(branches))
                branches.extend((ref,here,leave))
            if conditional:
                records.append((conditional,menu,game_id))
        if not branches:
            continue
        scores = np.array([r['score'] for r in finish(net,branches,'parent')])
        terminal_branches += len(scores)
        for conditional,menu,game_id in records:
            cluster = len(clusters)
            menu_deltas = []
            for board,qs in conditional.values():
                ref,cut,leave = scores[np.array(qs)[:,None]+np.arange(3)].T
                menu_deltas.extend(leave-ref)
                features.append(board);labels.append(np.mean(leave-cut));kinds.append(0)
                clusters.append(cluster);support.append(len(qs))
                game_ids.append(game_id)
            if menu is not None:
                features.append(menu);labels.append(np.mean(menu_deltas));kinds.append(1)
                clusters.append(cluster);support.append(len(menu_deltas))
                game_ids.append(game_id)
    np.savez_compressed(dest/f'rollouts-{shard}.npz',x=np.stack(features),y=labels,
                        kind=kinds,cluster=clusters,support=support,roots=len(samples),draws=draws,
                        terminal_branches=terminal_branches,games=games,game_ids=game_ids)
    print('shard',shard,'roots',len(samples),'labels',len(labels),flush=True)


@torch.no_grad()
def feature(net,p,action):
    state,x,ids = inputs([p])
    _,_,v = net.representation(state,x,ids)
    return v[ids==action][0].cpu().numpy()


def fit(head,x,y,weight):
    opt = torch.optim.AdamW(head.parameters(),lr=.0007,weight_decay=.015)
    for epoch in range(16):
        for batch in torch.randperm(len(y),device='cuda').split(128):
            err = head(x[batch]).flatten()-y[batch]
            opt.zero_grad()
            (err.square()*weight[batch]).sum().div(weight[batch].sum()).backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),1.)
            opt.step()


def train(shards,first):
    import copy
    torch.manual_seed(12908)
    net = model()
    files=[]
    for i in range(first,first+shards):
        corrected=DEST/f'conditional-{i}.npz'
        data=np.load(DEST/f'rollouts-{i}.npz')
        if 'support' not in data and corrected.exists():
            data=np.load(corrected)
        if RICH and 'support' not in data:
            raise ValueError('Recheck early shard observations with --reuse')
        files.append(data)
    x = torch.tensor(np.concatenate([v['x'] for v in files]),device='cuda')
    y = torch.tensor(np.concatenate([v['y'] for v in files])/100.,dtype=x.dtype,device='cuda')
    mass = np.concatenate([v['support'] if 'support' in v else np.full(len(v['x']),int(v['draws'])) for v in files])
    weight = torch.tensor(mass,device='cuda',dtype=x.dtype)
    if RICH:
        fold = np.concatenate([np.full(len(v['x']),i%2) for i,v in enumerate(files)])
        kind = np.concatenate([v['kind'] for v in files])
        # Menu value depends on the subsequent board policy. Estimate that
        # policy on other game seeds, then select its actual rollout payoff.
        forecast = np.empty(len(y))
        for f in range(2):
            head = copy.deepcopy(net.gain)
            tr = np.flatnonzero((fold!=f)&(kind==0))
            te = np.flatnonzero((fold==f)&(kind==0))
            fit(head,x[tr],y[tr],weight[tr])
            with torch.no_grad():
                forecast[te] = head(x[te]).flatten().cpu().numpy()*100.
        at = 0
        for v in files:
            for g in np.unique(v['cluster']):
                board = np.flatnonzero((v['cluster']==g)&(v['kind']==0))+at
                menu = np.flatnonzero((v['cluster']==g)&(v['kind']==1))+at
                if len(menu):
                    keep_cut = forecast[board]<=15.
                    correction = (y[board].cpu().numpy()*mass[board]*keep_cut).sum()/mass[board].sum()
                    y[menu] -= float(correction)
            at+=len(v['x'])
    fit(net.gain,x,y,weight)
    torch.save(dict(arch='trim-trajectory',forecast=False,state=net.cpu().state_dict(),margin=15.,cut_context=RICH,
                    parent_sha256=HASH),DEST/'candidate.pt')
    print('trained',len(y),'labels;',sum(int(d['roots']) for d in files),'roots',flush=True)


def games(net,seed,n,mode):
    rows = []
    for offset in range(0,n,96):
        group = [start(s,mode!='legacy') for s in range(seed+offset,seed+min(n,offset+96))]
        rows.extend(finish(net,group,mode))
    return [dict(row,seed=seed+i) for i,row in enumerate(rows)]


def evaluate(seed,n,mode,margin,selected=False):
    path = DEST/('best.pt' if selected else 'candidate.pt') if mode in ('new','ablate') else None
    net = model(path)
    net.margin = margin
    rows=games(net,seed,n,mode)
    publish(DEST/f'{mode}-{seed}-{n}-{margin:g}.json',dict(seed=seed,rows=rows,margin=margin,
            sha256=digest(path or PARENT)))
    print(mode,seed,n,margin,np.mean([r['score'] for r in rows]),flush=True)
    return rows


def qualify():
    from search_report import pair, stats
    select_seed, test_seed = 40001000,42000000
    candidate=DEST/'candidate.pt'
    curve=[]
    for margin in (0.,8.,15.,25.):
        rows=evaluate(select_seed,256,'new',margin)
        curve.append(dict(margin=margin,mean=np.mean([r['score'] for r in rows]),
                          fresh_returns=sum(r.get('fresh_return',0) for r in rows)))
    # Select an operating point for a policy that actually uses the new option.
    active=[r for r in curve if r['fresh_returns']>0]
    selected=max(active or curve,key=lambda r:r['mean'])
    margin=selected['margin']
    ck=torch.load(candidate,map_location='cpu')
    ck['margin']=margin
    torch.save(ck,DEST/'best.pt')
    publish(DEST/'selection.json',dict(development_seed=select_seed,games=256,curve=curve,
            selected=selected,sha256=digest(DEST/'best.pt')))
    results={m:evaluate(test_seed,512,m,margin,True) for m in ('legacy','forced','new','ablate')}
    summary={}
    for mode,rows in results.items():
        summary[mode]=dict(**stats(rows),wrong=sum(r['wrong'] for r in rows),
            fresh_returns=sum(r.get('fresh_return',0) for r in rows),
            reentry_returns=sum(r.get('reentry_return',0) for r in rows),
            games_with_fresh_return=sum(r.get('fresh_return',0)>0 for r in rows),
            fresh_during_rice_refill=sum(r.get('trim_during_rice_refill',0) for r in rows),
            fresh_cancelled_serve=sum(r.get('trim_cancelled_serve',0) for r in rows))
    paired={f'new_vs_{m}':pair(results['new'],results[m]) for m in ('legacy','forced','ablate')}
    publish(DEST/'heldout.json',dict(seed=test_seed,count=512,models=summary,paired=paired,
            selected_sha256=digest(DEST/'best.pt'),parent_sha256=HASH))
    print(paired,flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser()
    p.add_argument('job',choices=('collect','train','eval','qualify'))
    p.add_argument('--index',type=int,default=0)
    p.add_argument('--count',type=int,default=12)
    p.add_argument('--draws',type=int,default=3)
    p.add_argument('--reuse',action='store_true')
    p.add_argument('--mode',default='new',choices=('new','legacy','forced','ablate'))
    p.add_argument('--seed',type=int,default=40000000)
    p.add_argument('--margin',type=float,default=15.)
    a = p.parse_args()
    if a.count<1 or a.draws<1 or a.index<0 or (RICH and a.job=='train' and a.count<2):
        p.error('Use positive counts and draws, a nonnegative shard index, and at least two training shards.')
    DEST.mkdir(parents=True,exist_ok=True)
    begin = time.monotonic()
    if a.job=='collect':
        collect(model(),a.index,a.count,a.draws,a.reuse)
    elif a.job=='train':
        train(a.count,a.index)
    elif a.job=='qualify':
        qualify()
    else:
        evaluate(a.seed,a.count,a.mode,a.margin)
    print('seconds',round(time.monotonic()-begin,2),flush=True)
