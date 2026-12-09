"""Collect larger terminal Monte Carlo datasets and train single-pass students."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from averaged_mc_data import collect_shard, GAMES
from averaged_mc_fit import distill_targets, packed, older_search_examples
from expanded_strategy_study import RUN, BASE, GUIDED, REF, scores, mean, mix_weights, finalize_averages
from fresh_trim_train import Pool, saved, digest, checkpoint
from offline_eval import freeze
from search_core import publish
from search_report import read, pair, stats


ROOT = RUN/'mc'
PARENT = RUN/'ppo-final/best.pt'
TRAIN, DEV, SELECT, TEST = 82000000, 82100000, 82200000, 82300000
RERANK=82250000
SIZES = (32,64,96)


def setup():
    ppo = read(RUN/'ppo-final/result.json')
    if ppo['winner'] != digest(PARENT):
        raise ValueError('The fixed PPO checkpoint changed')
    ROOT.mkdir(parents=True,exist_ok=True)
    freeze(ROOT/'protocol.json', dict(parent=ppo['winner'],training=TRAIN,shards=list(SIZES),
           games_per_shard=GAMES,dev=[DEV,512],select=[SELECT,2048],rerank=[RERANK,4096],test=[TEST,8192],
           search='Up to five actions on two common draws for eight decisions, then up to three '
                  'finalists on eight independent common draws to terminal at every root',
           selection='Screen on 2048, select among three distinct finalists and the parent on a fresh 4096, then lock',
           modes=['returns','trajectory'],parameters=98146))
    return ppo['winner']


def dataset(parts, parent_hash):
    pieces, meta = [], []
    for index in range(parts):
        path = ROOT/'search'/f'part-{index:03}.npz'
        info = read(path.with_suffix('.json'))
        assert info['parent']==parent_hash and info['sha256']==digest(path) and info['terminal_finalists']
        assert info['first']==TRAIN+index*GAMES
        with np.load(path) as file:
            arrays={k:file[k] for k in file.files}
        measured = arrays['returns'][arrays['options']>=0]
        if not np.isfinite(measured).all() or (measured%10!=0).any():
            raise ValueError('Every legal finalist must have eight terminal scores')
        pieces.append(arrays)
        meta.append(info)
    data={k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}
    data.update(distill_targets(data))
    return data,meta


def fit(pool,parts,mode,draw):
    folder = ROOT/f'{mode}-{parts}-{draw}'
    folder.mkdir(parents=True,exist_ok=True)
    curve=folder/'curve.json'
    if curve.exists() and read(curve).get('complete'):
        return folder/'best.pt'
    parent_hash=digest(PARENT)
    raw,meta=dataset(parts,parent_hash)
    d=packed(raw)
    train=raw['seed']%13!=0
    eligible=np.flatnonzero(train)
    changed=np.flatnonzero(train & (raw['action']!=raw['opt'][:,0]) & (raw['priority']>3))
    steady=np.flatnonzero(train & (raw['action']==raw['opt'][:,0]))
    anchors=np.flatnonzero(raw['anchor_seed']%13!=0)
    assert len(changed) and len(steady)
    torch.manual_seed(draw)
    rng=np.random.default_rng(draw)
    net=saved(PARENT)
    archive=older_search_examples() if mode=='trajectory' else None
    opt=torch.optim.AdamW(net.parameters(),lr=.000026 if mode=='trajectory' else .000018,weight_decay=.0001)
    base=scores(pool,PARENT,DEV,512)
    best=mean(base)
    shutil.copy2(PARENT,folder/'best.pt')
    report=dict(parent=parent_hash,mode=mode,draw=draw,parts=parts,roots=len(train),
                training_roots=len(eligible),positive_roots=len(changed),anchor_roots=len(anchors),
                games=parts*GAMES,branches=sum(p['screen']+p['confirm'] for p in meta),
                decisions=sum(p['decisions'] for p in meta),baseline=best,curve=[],best_step=0)
    start=time.monotonic()
    comparisons=torch.arange(256,device='cuda')
    recent=[]
    for step in range(1,2049):
        ix=np.r_[rng.choice(eligible,128),rng.choice(changed,80),rng.choice(steady,48)]
        logits,v=net(d['state'][ix],d['x'][ix].float(),d['ids'][ix])
        prior=d['logits'][ix]
        prop=d['opt'][ix]
        delta=(logits-prior).gather(1,prop)
        label=(d['goal'][ix]/24).clamp(-5,5)
        weight=d['weight'][ix]
        loss=(weight*F.smooth_l1_loss(delta[:,:,None]-delta[:,None,:],label,reduction='none')).sum()/weight.sum().clamp_min(1)
        executed=d['action'][ix].long()
        column=(prop==executed[:,None]).long().argmax(1)
        confidence=d['goal'][ix][comparisons,column,0].clamp_min(0)
        margin=logits[comparisons,executed]-logits[comparisons,prop[:,0]]
        loss+=.35*((confidence/(confidence+16))*F.softplus(.5-margin)).mean()
        if mode=='trajectory':
            # Emphasize changes the search teacher actually carried through. Ties preserve
            # the parent's relative action distribution; the auxiliary critic sees game returns.
            target=prior.softmax(1)
            transfer=(confidence/(confidence+24)).clamp(max=.8)[:,None]
            target=((1-transfer)*target).scatter_add(1,executed[:,None],transfer)
            loss+=.7*F.kl_div(logits.log_softmax(1),target,reduction='batchmean')
            j=rng.integers(len(archive[0]),size=64)
            s,x,a,default,took,gain=(t[j] for t in archive)
            az,_=net(s,x.float(),a)
            m=az.gather(1,took[:,None].long())-az.gather(1,default[:,None].long())
            loss+=.14*((gain/(gain+18))*F.softplus(.5-m.flatten())).mean()
        loss+=.04*F.smooth_l1_loss(v,d['remaining'][ix].float()/100.)
        loss+=.45*F.kl_div(logits[:128].log_softmax(1),prior[:128].softmax(1),reduction='batchmean')
        j=rng.choice(anchors,128)
        az,_=net(d['anchor_state'][j],d['anchor_x'][j].float(),d['anchor_ids'][j])
        loss+=F.kl_div(az.log_softmax(1),d['anchor_logits'][j].softmax(1),reduction='batchmean')
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
        opt.step()
        if step not in (16,48,96,192,384,768,1280,2048):
            continue
        point=folder/f'point-{step}.pt'
        checkpoint(net,point,mode,step)
        recent.append(point)
        averaged=folder/f'average-{step}.pt'
        mix_weights(averaged,[PARENT]+recent[-3:],[1]+[1]*len(recent[-3:]),step)
        measured=[]
        for candidate in (point,averaged):
            rows=scores(pool,candidate,DEV,512)
            value=mean(rows)
            measured.append(value)
            if value>best:
                best=value
                shutil.copy2(candidate,folder/'best.pt')
                report['best_step']=step
        report['curve'].append(dict(step=step,mean=measured[0],average_mean=measured[1],seconds=time.monotonic()-start))
        publish(curve,report)
        if step>=768 and step-report['best_step']>=640:
            break
    report.update(complete=True,best=best,seconds=time.monotonic()-start)
    publish(curve,report)
    print('Distill',parts,mode,draw,'best',best,report['best_step'],flush=True)
    return folder/'best.pt'


def collect(first,parts,workers):
    parent_hash=setup()
    job=partial(collect_shard,root=ROOT,parent=PARENT,parent_hash=parent_hash,first_seed=TRAIN,terminal_finalists=True)
    pending=[i for i in range(first,parts) if not (ROOT/'search'/f'part-{i:03}.json').exists()]
    started=time.monotonic()
    with ProcessPoolExecutor(workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        list(pool.map(job,range(first,parts)))
    if pending:
        marks=[read(ROOT/'search'/f'part-{i:03}.json') for i in pending]
        publish(ROOT/'timing'/f'{pending[0]:03}-{pending[-1]:03}.json',dict(
                indexes=pending,workers=workers,seconds=time.monotonic()-started,
                branches=sum(m['screen']+m['confirm'] for m in marks),
                decisions=sum(m['decisions'] for m in marks)))


def compare(pool,choices):
    held=[]
    all_search=[]
    for index in range(SIZES[-1]):
        meta=read(ROOT/'search'/f'part-{index:03}.json')
        for offset,score in enumerate(meta['scores']):
            row=dict(seed=meta['first']+offset,score=int(score))
            all_search.append(row)
            if row['seed']%13==0:
                held.append(row)
    reference=scores(pool,PARENT,TRAIN,len(all_search))
    select={k:scores(pool,p,SELECT,2048) for k,p in choices.items()}
    finalists={}
    for label in sorted(choices,key=lambda k:-mean(select[k])):
        identity=digest(choices[label])
        if identity not in finalists:
            finalists[identity]=label
        if len(finalists)==3:
            break
    finalists.setdefault(digest(PARENT),'ppo')
    rerank={k:scores(pool,choices[k],RERANK,4096) for k in finalists.values()}
    best=max(rerank,key=lambda name:mean(rerank[name]))
    shutil.copy2(choices[best],ROOT/'best.pt')
    result=dict(winner=best,sha256=digest(ROOT/'best.pt'),parent=digest(PARENT),
        select={k:dict(mean=mean(v),vs_parent=pair(v,select['ppo'])) for k,v in select.items()},
        rerank={k:dict(mean=mean(v),vs_parent=pair(v,scores(pool,PARENT,RERANK,4096))) for k,v in rerank.items()},
        search=dict(all=pair(all_search,reference),unused_for_gradients=pair(held,reference)))
    publish(ROOT/'selection.json',result)
    test={k:scores(pool,path,TEST,8192) for k,path in
          dict(winner=ROOT/'best.pt',ppo=PARENT,first_ppo=RUN/'ppo/best.pt',previous=BASE,
               old_mc=FRESH_MC,guided=GUIDED,trajectory=REF).items()}
    result.update(test={k:stats(rows) for k,rows in test.items()},
                  behavior={k:dict(wrong=int(sum(r['wrong'] for r in rows)),
                        long_wait_rate=float(np.mean([r['long_waits']>0 for r in rows])),
                        **{metric:float(np.mean([r[metric] for r in rows])) for metric in
                           ('delivered','wait_s','bonus_points','prep_beyond_open_demand','finish_last10',
                            'fresh_returns','reentry_returns')}) for k,rows in test.items()},
                  vs={k:pair(test['winner'],rows) for k,rows in test.items() if k!='winner'})
    publish(ROOT/'result.json',result)
    print('Final',best,result['vs'],flush=True)


FRESH_MC=BASE.parents[1]/'averaged-mc/best.pt'


@torch.inference_mode()
def audit_holdout():
    report=read(ROOT/'result.json')
    assert report['sha256']==digest(ROOT/'best.pt')
    data,_=dataset(SIZES[-1],report['parent'])
    ix=np.flatnonzero(data['seed']%13==0)
    arrays=[torch.as_tensor(data[k][ix],device='cuda') for k in ('state','x','ids')]
    proposals={}
    for label,path in dict(parent=PARENT,student=ROOT/'best.pt',trajectory=REF).items():
        net=saved(path)
        proposals[label]=torch.cat([net(s,x.float(),a)[0].argmax(1)
                                    for s,x,a in zip(*(v.split(256) for v in arrays))]).cpu().numpy()
    options=data['options'][ix]
    draws=data['returns'][ix].astype(float)
    seeds=data['seed'][ix]
    def estimated(difference,mask):
        sub=seeds[mask]
        # Resample games because there can be multiple roots from the same game.
        groups=np.unique(sub)
        totals=np.array([difference[sub==g].sum() for g in groups])
        counts=np.array([(sub==g).sum() for g in groups])
        rng=np.random.default_rng(81017)
        selected=rng.integers(0,len(groups),(5000,len(groups)))
        means=totals[selected].sum(1)/counts[selected].sum(1)
        return dict(roots=len(sub),games=len(groups),mean=float(difference.mean()),ci=np.quantile(means,[.025,.975]).tolist())
    cuts=data['first_slice'][ix]
    board=data['state'][ix,0,6]>0
    output={}
    for phase,mask in dict(all=np.ones(len(ix),bool),inventory=~board,first_slice=cuts,other_board=board&~cuts).items():
        same=proposals['student']==proposals['trajectory']
        covered=np.all(np.stack([(options==proposals[k][:,None]).any(1) for k in ('student','trajectory')]),axis=0)
        use=mask&~same&covered
        entry=dict(roots=int(mask.sum()),disagree=int((mask&~same).sum()),compared=int(use.sum()))
        if use.any():
            p,q=[(options[use]==proposals[k][use,None]).argmax(1) for k in ('student','trajectory')]
            values=draws[use].mean(2)
            rows=np.arange(use.sum())
            entry['trajectory_minus_student']=estimated(values[rows,q]-values[rows,p],use)
        output[phase]=entry
    use=(options==proposals['student'][:,None]).any(1)
    parent_col=(options[use]==proposals['student'][use,None]).argmax(1)
    # Compare search's first four draws with its other four, and reverse halves.
    left,right=draws[use,:,:4].mean(2),draws[use,:,4:].mean(2)
    rows=np.arange(use.sum())
    gain=.5*(right[rows,np.nanargmax(left,axis=1)]-right[rows,parent_col]
             +left[rows,np.nanargmax(right,axis=1)]-left[rows,parent_col])
    publish(ROOT/'holdout-decisions.json',dict(sha256=report['sha256'],groups=output,
            search_minus_student_where_scored=estimated(gain,use)))


def run(workers):
    if not (RUN/'ppo-final/result.json').exists():
        pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
        try:
            finalize_averages(pool)
        finally:
            pool.close()
        torch.cuda.empty_cache()
    setup()
    if (ROOT/'result.json').exists():
        assert digest(ROOT/'best.pt')==read(ROOT/'result.json')['sha256']
        if not (ROOT/'holdout-decisions.json').exists():
            audit_holdout()
        return
    choices={'ppo':PARENT}
    scheduling=ROOT/'workers.json'
    if scheduling.exists():
        workers=read(scheduling)['selected']
    else:
        throughput={}
        meminfo=Path('/proc/meminfo').read_text().splitlines()
        total_kib=int(next(line for line in meminfo if line.startswith('MemTotal:')).split()[1])
        # Each spawned search process loads a separate Torch runtime and CUDA context.
        # Leave RAM for the controller, page cache and the Windows/WSL bridge.
        alternative=max(1,workers-1) if total_kib<10*1024**2 else min(workers+2,6)
        for first,concurrency in ((0,workers),(12,alternative)):
            tick=time.monotonic()
            try:
                collect(first,first+12,concurrency)
            except RuntimeError as exc:
                if 'out of memory' not in str(exc).lower() or concurrency<=workers:
                    raise
                collect(first,first+12,workers)
                break
            # Use the recorded worker time so a resumed, already-completed block
            # does not look faster than fresh work.
            marks=[read(ROOT/'search'/f'part-{i:03}.json') for i in range(first,first+12)]
            estimated=sum(m['decisions'] for m in marks)*concurrency/sum(m['seconds'] for m in marks)
            measurement=dict(decisions_per_second=estimated,invocation_seconds=time.monotonic()-tick)
            timing=ROOT/'timing'/f'{first:03}-{first+11:03}.json'
            if timing.exists():
                measurement['collection_wall_seconds']=read(timing)['seconds']
            throughput[str(concurrency)]=measurement
        workers=int(max(throughput,key=lambda k:throughput[k]['decisions_per_second']))
        publish(scheduling,dict(selected=workers,measurements=throughput))
    previous=24
    for parts in SIZES:
        collect(previous,parts,workers)
        previous=parts
        pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
        try:
            for mode in ('returns','trajectory'):
                for draw in ((613,977) if parts==SIZES[-1] else (613,)):
                    choices[f'{mode}-{parts}-{draw}']=fit(pool,parts,mode,draw)
        finally:
            pool.close()
        torch.cuda.empty_cache()
    pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
    try:
        compare(pool,choices)
    finally:
        pool.close()
    audit_holdout()


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--workers',type=int,default=4)
    args=cli.parse_args()
    if not 1<=args.workers<=8:
        cli.error('Expected 1 to 8 search workers')
    torch.set_num_threads(1)
    run(args.workers)
