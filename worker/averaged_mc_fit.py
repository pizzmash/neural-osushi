"""Distill Monte Carlo returns into a single policy of the original size."""
import argparse
import json
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from averaged_mc_data import ROOT, PARENT, PARENT_HASH, DEV, SELECT, TEST, TRAIN, GAMES, protocol
from fresh_trim_policy import ClockDistilledPolicy, PairedGainPolicy
from fresh_trim_train import REF, REF_HASH, Pool, evaluate, saved, digest
from offline_eval import freeze
from planning_env import END_FRAME
from search_core import publish
from search_report import pair, stats
from token_rollout import BASE


def read(path):
    return json.loads(path.read_text())


def records(parts,terminal_parts=0,all_terminal=False):
    pieces=[]
    for index in range(parts):
        path=ROOT/'search'/f'part-{index:03d}.npz'
        marker=read(path.with_suffix('.json'))
        if marker['parent']!=PARENT_HASH or digest(path)!=marker['sha256']:
            raise ValueError(path)
        with np.load(path) as source:
            piece={k:source[k] for k in source.files}
        piece['remeasured']=np.zeros(len(piece['seed']),bool)
        if index<terminal_parts:
            for folder in (('terminal','terminal-rest') if all_terminal else ('terminal',)):
                exact=ROOT/folder/path.name
                meta=read(exact.with_suffix('.json'))
                assert meta['source']==marker['sha256'] and meta['sha256']==digest(exact)
                with np.load(exact) as archive:
                    rows=archive['rows']
                    assert not piece['remeasured'][rows].any()
                    piece['returns'][rows]=archive['returns']
                    piece['remeasured'][rows]=True
            if all_terminal:
                np.testing.assert_array_equal(piece['remeasured'],piece['frame']<END_FRAME-36*60)
                legal=piece['options']>=0
                if not np.isfinite(piece['returns'][legal]).all() or np.isfinite(piece['returns'][~legal]).any():
                    raise ValueError('Every measured action needs eight terminal returns')
                observed=piece['returns'][legal]
                if (observed%10!=0).any():
                    raise ValueError('A terminal score was mixed with a value estimate')
        pieces.append(piece)
    return {k:np.concatenate([p[k] for p in pieces]) for k in pieces[0]}


def distill_targets(data):
    # Work with paired future-order differences. A comparison that changes sign
    # on independent halves carries less weight. Missing tree branches get no vote.
    opt=data['options']
    valid=opt>=0
    assert np.all(opt[:,0]==data['logits'].argmax(1))
    diff=data['returns']-data['returns'][:,:1]
    pairs=diff[:,:,None]-diff[:,None,:]
    count=np.isfinite(pairs).sum(-1)
    avg=np.nansum(pairs,axis=-1)/np.maximum(count,1)
    se=np.sqrt(np.nansum((pairs-avg[...,None])**2,axis=-1)/np.maximum(count*(count-1),1))
    left=np.nansum(pairs[...,::2],axis=-1)
    right=np.nansum(pairs[...,1::2],axis=-1)
    gain=np.sign(avg)*np.maximum(np.abs(avg)-.6*se,0.)
    weight=np.triu(valid[:,:,None]&valid[:,None,:],1)*(.12+.88*(left*right>0))/(1+(se/30.)**2)
    return dict(opt=np.maximum(0,opt).astype('int64'),goal=gain.astype('f'),weight=weight.astype('f'),
                priority=np.where(valid,gain[:,:,0],0.).max(1))


def packed(data):
    keys=('state','x','ids','logits','remaining','action','opt','goal','weight',
          'anchor_state','anchor_x','anchor_ids','anchor_logits')
    return {k:torch.as_tensor(data[k],device='cuda') for k in keys}


def checkpoint(net,path,mode,step):
    tmp=path.with_suffix('.tmp')
    arch='fresh-trim-clock' if isinstance(net,ClockDistilledPolicy) else 'fresh-trim'
    extra={}
    if isinstance(net,PairedGainPolicy):
        arch='fresh-trim-gain'
        extra['threshold']=net.threshold
    torch.save(dict(arch=arch,state=net.state_dict(),forecast=False,stage=mode,step=step,
                    parent_sha256=PARENT_HASH,**extra),tmp)
    tmp.replace(path)


def prepare_clock(data):
    net=ClockDistilledPolicy(np.loadtxt(BASE,delimiter=',').shape).cuda().eval()
    net.load_state_dict(torch.load(PARENT,map_location='cpu')['state'])
    with torch.no_grad():
        assert not np.any(data['state'][:,:,18:37]) and not np.any(data['anchor_state'][:,:,18:37])
        net.token.weight[:,18:37].zero_()
    return net


def evaluation(pool,path,seed,n):
    name=digest(path)
    cache=ROOT/'scores'/f'{name}-{seed}-{n}.json'
    if cache.exists():
        rows=read(cache)
    else:
        rows=evaluate(saved(path),pool,seed,n)
        publish(cache,rows)
    if [r['seed'] for r in rows]!=list(range(seed,seed+n)):
        raise ValueError(cache)
    return rows


def older_search_examples():
    """Use only unambiguous inventory-screen observations from pre-trajectory search games."""
    from offline_preferences import SOURCE, OUT as old_run
    groups=[]
    rng=np.random.default_rng(49036)
    for stage in ('trajectory3','trajectory4'):
        for marker in sorted((SOURCE/stage).glob('shard-*.json')):
            meta=read(marker)
            path=marker.with_suffix('.npz')
            if digest(path)!=meta['sha256']:
                raise ValueError(path)
            with np.load(path) as src,np.load(old_run/'features'/stage/path.name) as extra:
                assert str(extra['source'])==meta['sha256']
                eligible=np.flatnonzero((src['state'][:,0,6]==0)&(src['seeds']%13!=0))
                idx=rng.choice(eligible,min(384,len(eligible)),replace=False)
                st=src['state'][idx].copy()
                stock=st[:,1:3,0]
                st[:,1:3,38]=(stock>0)&(stock<1)
                opt=src['options'][idx]
                q=src['returns'][idx]
                # Compare the actually executed search choice to the original proposal.
                executed=extra['executed'][idx]
                matched=(opt==executed[:,None])&(opt>=0)
                loc=matched.argmax(1)
                delta=q[np.arange(len(idx)),loc]-q[:,0]
                support=delta.mean(1)-delta.std(1,ddof=1)/np.sqrt(delta.shape[1])
                ok=matched.any(1)&(loc>0)&(support>3)
                if ok.any():
                    groups.append((st[ok],extra['x'][idx][ok],src['ids'][idx][ok],
                                   opt[ok,0],executed[ok],support[ok].astype('f')))
    return [torch.as_tensor(np.concatenate(items),device='cuda') for items in zip(*groups)]


def fit(pool,mode,parts,steps,terminal_parts=0):
    folder=ROOT/f'{mode}-{parts}'
    folder.mkdir(parents=True,exist_ok=True)
    curve_path=folder/'curve.json'
    if curve_path.exists() and read(curve_path).get('complete'):
        return
    data=records(parts,terminal_parts,all_terminal=mode=='terminal-all')
    targets=distill_targets(data)
    data.update(targets)
    seed=1492
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    if mode=='clock':
        net=prepare_clock(data)
    elif mode=='terminal-all':
        net=saved(ROOT/f'exact-{parts}'/'best.pt')
    elif mode=='exact':
        net=saved(ROOT/f'clock-{parts}'/'best.pt')
    else:
        net=saved(PARENT)
    assert sum(p.numel() for p in net.parameters())==98146
    d=packed(data)
    archive=older_search_examples() if mode=='archive' else None
    train=data['seed']%13!=0
    terminal=data['frame']>=END_FRAME-36*60
    if mode=='clock':
        train=train&terminal
    all_rows=np.flatnonzero(train)
    changed=np.flatnonzero(train&(data['action']!=data['opt'][:,0])&(data['priority']>5))
    late=np.flatnonzero(train&terminal)
    confirmed=np.flatnonzero(train&data['remeasured'])
    anchors=np.flatnonzero(data['anchor_seed']%13!=0)
    if not len(changed):
        raise ValueError('No supported action changes')
    # Fit the time-conditioned readout on frozen action embeddings. At deployment
    # these weights occupy the parent's unused inputs and count toward its 98,146.
    if mode=='clock':
        with torch.no_grad():
            representations=[]
            for s,x,a in zip(*(d[k].split(256) for k in ('state','x','ids'))):
                h,_=net.action_features(s,x.float(),a)
                representations.append(F.layer_norm(h,(64,)).to(torch.float16))
            hidden=torch.cat(representations)
            seconds=d['state'][:,0,:1]*180
            centers=torch.arange(19,device='cuda')*(36./19)
            basis=(1-(seconds-centers).abs()/(36./19)).clamp_min(0.)
        readout=torch.nn.Parameter(torch.zeros(64,19,device='cuda'))
        optimizer=torch.optim.AdamW([readout],lr=.002)
    else:
        fast=[p for n,p in net.named_parameters() if n=='prior' or n.startswith('candidate.')]
        slow=[p for n,p in net.named_parameters() if n!='prior' and not n.startswith('candidate.')]
        optimizer=torch.optim.AdamW([dict(params=fast,lr=.00018 if mode=='mirror' else .00012),
                                     dict(params=slow,lr=.000032 if mode=='mirror' else .000016)],
                                    weight_decay=.0001)
    base=evaluation(pool,PARENT,DEV,512)
    best=-np.inf
    begin=time.monotonic()
    log=dict(mode=mode,parts=parts,terminal_parts=terminal_parts,train_roots=len(all_rows),reliable_changes=len(changed),
             archived_executed_preferences=len(archive[0]) if archive else 0,
             train_games=len(np.unique(data['seed'][all_rows])),parent=PARENT_HASH,curve=[])
    early_states=[]
    for step in range(steps+1):
        if step in (0,64,192,512,1024,2048,steps):
            if mode=='clock':
                with torch.no_grad():
                    net.token.weight[:,18:37].copy_(readout)
            rows=evaluate(net,pool,DEV,512)
            paired=pair(rows,base)
            if step==0 and mode not in ('exact','terminal-all') and (paired['wins'] or paired['losses']):
                raise ValueError('Step zero did not reproduce the parent')
            entry=dict(step=step,mean=float(np.mean([r['score'] for r in rows])),
                       paired=paired,seconds=time.monotonic()-begin)
            if entry['mean']>best:
                best=entry['mean']
                checkpoint(net,folder/'best.pt',mode,step)
                log['best']=entry
            log['curve'].append(entry)
            if parts==32 and mode!='clock' and step in (64,192,512):
                early_states.append({k:v.detach().cpu().clone() for k,v in net.state_dict().items()})
            publish(curve_path,log)
            print(mode,step,round(paired['delta'],2),flush=True)
        if step==steps:
            break
        ix=np.r_[rng.choice(all_rows,144),rng.choice(changed,64),rng.choice(late,48)]
        if mode in ('exact','terminal-all'):
            ix[-48:]=rng.choice(confirmed,48)
        prior=d['logits'][ix]
        if mode=='clock':
            z=prior+(hidden[ix].float()*(basis[ix]@readout.T)[:,None]).sum(-1)
        else:
            z,v=net(d['state'][ix],d['x'][ix].float(),d['ids'][ix])
        opt=d['opt'][ix]
        goal=(d['goal'][ix]/22.).clamp(-5,5)
        # Learn how much to change the parent's relative odds on measured moves.
        adjustment=(z-prior).gather(1,opt)
        residual=adjustment[:,:,None]-adjustment[:,None,:]
        weights=d['weight'][ix]
        ranking=(weights*F.smooth_l1_loss(residual,goal,reduction='none')).sum()/weights.sum().clamp_min(1)
        took=d['action'][ix,None].long()
        default=opt[:,:1]
        margin=(z.gather(1,took)-z.gather(1,default)).squeeze(1)
        taken_slot=(d['opt'][ix]==took).long().argmax(1)
        support=d['goal'][ix][torch.arange(len(ix),device='cuda'),taken_slot,0]>0
        behavior=((took!=default).flatten()*support*F.softplus(.5-margin)).mean()
        anchor=F.kl_div(z[:144].log_softmax(1),prior[:144].softmax(1),reduction='batchmean')
        loss=ranking+.22*behavior+.34*anchor
        if mode in ('exact','terminal-all'):
            # A reliable gain can warrant overturning a large prior logit gap.
            # Weak or inconsistent comparisons contribute mainly to the anchor.
            evidence=d['goal'][ix]
            confidence=weights*(evidence.abs()/(12.+evidence.abs()))
            preference=z.gather(1,opt)
            margin=preference[:,:,None]-preference[:,None,:]
            required=(evidence.abs()/40.).clamp(.2,2.)
            pref_loss=(confidence*F.softplus(required-margin*evidence.sign())).sum()/confidence.sum().clamp_min(1)
            loss=.55*ranking+.50*pref_loss+.22*behavior+.38*anchor
        if mode=='mirror':
            # Transfer enough probability to overturn a confident incumbent when
            # the measured score warrants it. Unsearched moves retain relative odds.
            incumbent=opt[:,:1]
            gain,local=d['goal'][ix,:,0].max(1,keepdim=True)
            new=opt.gather(1,local)
            old=prior.softmax(1)
            odds_gap=(old.gather(1,incumbent)-old.gather(1,new)).clamp_min(0.)
            confirmation=(d['weight'][ix,0].gather(1,local)).clamp(0,1)
            credit=(gain/(gain+12.))*(.25+.75*confirmation)
            move=(credit*(.25+odds_gap)/(1+odds_gap)).clamp(0,.85)
            improved=((1-move)*old).scatter_add(1,new,move)
            loss=F.kl_div(z.log_softmax(1),improved,reduction='batchmean')+.14*ranking+.10*behavior
        if mode=='clock':
            loss+=.06*(readout[:,1:]-readout[:,:-1]).square().sum(0).mean()
        else:
            j=rng.choice(anchors,96)
            az,_=net(d['anchor_state'][j],d['anchor_x'][j].float(),d['anchor_ids'][j])
            loss+=.75*F.kl_div(az.log_softmax(1),d['anchor_logits'][j].softmax(1),reduction='batchmean')
            loss+=.04*F.smooth_l1_loss(v,d['remaining'][ix].float()/100.)
            if archive:
                j=rng.choice(len(archive[0]),96)
                s,x,a,incumbent,chosen,gain=(item[j] for item in archive)
                az,_=net(s,x.float(),a)
                margin=(az.gather(1,chosen[:,None].long())-az.gather(1,incumbent[:,None].long())).flatten()
                loss+=.20*((gain/(gain+18))*F.softplus(.5-margin)).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([readout] if mode=='clock' else net.parameters(),1.)
        optimizer.step()
    if len(early_states)==3:
        net.load_state_dict({k:torch.stack([state[k] for state in early_states]).mean(0)
                             for k in early_states[0]})
        rows=evaluate(net,pool,DEV,512)
        entry=dict(step='mean-64-192-512',mean=float(np.mean([r['score'] for r in rows])),
                   paired=pair(rows,base),seconds=time.monotonic()-begin)
        log['curve'].append(entry)
        if entry['mean']>best:
            checkpoint(net,folder/'best.pt',mode,entry['step'])
            log['best']=entry
    log.update(complete=True,seconds=time.monotonic()-begin)
    publish(curve_path,log)


def fit_gain(pool,parts,terminal_parts,steps):
    folder=ROOT/f'gain-{parts}-{terminal_parts}'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'curve.json').exists() and read(folder/'curve.json').get('complete'):
        return
    data=records(parts,terminal_parts)
    data.update(distill_targets(data))
    assert not np.any(data['state'][:,:,18:37]) and not np.any(data['anchor_state'][:,:,18:37])
    torch.manual_seed(3912)
    rng=np.random.default_rng(3912)
    net=PairedGainPolicy(np.loadtxt(BASE,delimiter=',').shape).cuda().eval()
    net.load_state_dict(torch.load(PARENT,map_location='cpu')['state'])
    assert sum(p.numel() for p in net.parameters())==98146
    d=packed(data)
    with torch.no_grad():
        net.token.weight[:,18:37].zero_()
        features=[]
        for s,x,a in zip(*(d[k].split(256) for k in ('state','x','ids'))):
            cmp,_,_=net.comparison_inputs(s,x.float(),a)
            features.append(cmp.half())
        features=torch.cat(features)
    w=torch.nn.Parameter(torch.zeros(64,19,device='cuda'))
    with torch.no_grad():
        torch.nn.init.xavier_uniform_(w[:,:18])
    opt=torch.optim.AdamW([w],lr=.0018,weight_decay=.001)
    valid=data['seed']%13!=0
    all_rows=np.flatnonzero(valid)
    better=np.flatnonzero(valid&(data['priority']>6))
    exact=(data['frame']>=END_FRAME-36*60)|data['remeasured']
    measured=np.flatnonzero(valid&exact)
    log=dict(parent=PARENT_HASH,terminal_parts=terminal_parts,parts=parts,curve=[],train_roots=len(all_rows))
    base=evaluation(pool,PARENT,DEV,512)
    best=-np.inf
    for step in range(steps+1):
        if step in (0,128,512,1536,steps):
            with torch.no_grad():
                net.token.weight[:,18:37].copy_(w)
            for threshold in ([8.] if step==0 else [5.,14.]):
                net.threshold=threshold
                test=evaluate(net,pool,DEV,512)
                diff=pair(test,base)
                if step==0:
                    assert diff['ties']==len(base)
                entry=dict(step=step,threshold=threshold,paired=diff,mean=float(np.mean([r['score'] for r in test])))
                log['curve'].append(entry)
                if entry['mean']>best:
                    best=entry['mean']
                    log['best']=entry
                    checkpoint(net,folder/'best.pt','gain',step)
                publish(folder/'curve.json',log)
                print('gain',step,threshold,round(diff['delta'],2),flush=True)
        if step==steps:
            break
        ix=np.r_[rng.choice(all_rows,160),rng.choice(better,32),rng.choice(measured,64)]
        prediction=net.estimated_gain(features[ix].float(),w).gather(1,d['opt'][ix])
        diff=prediction[:,:,None]-prediction[:,None,:]
        goal=(d['goal'][ix]/50.).clamp(-5,5)
        # Include zero-advantage pairs: an action cannot earn an override solely
        # by appearing often in a batch that oversamples successful changes.
        observed=d['weight'][ix]
        precise=torch.as_tensor(np.where(exact[ix],1.,.55).astype('f'),device='cuda')[:,None,None]
        weight=precise*(observed+.18*(observed>0))
        loss=(weight*F.smooth_l1_loss(diff,goal,reduction='none',beta=.35)).sum()/weight.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([w],1.)
        opt.step()
    log['complete']=True
    publish(folder/'curve.json',log)


def combine(pool,parts):
    """Average compatible checkpoints and test the learned closing readout in the same network."""
    folder=ROOT/f'combined-{parts}'
    folder.mkdir(parents=True,exist_ok=True)
    base=evaluation(pool,PARENT,DEV,512)
    get=lambda name:torch.load(ROOT/f'{name}-{parts}'/'best.pt',map_location='cpu')['state']
    plain, archive, exact, clock=(get(name) for name in ('whole','archive','exact','clock'))
    mixes=[([plain,archive],[.5,.5],clock),([plain,exact],[.5,.5],exact),
           ([plain,archive,exact],[.4,.2,.4],exact),([archive,exact],[.5,.5],clock)]
    log=dict(parent=PARENT_HASH,curve=[])
    best=-np.inf
    for i,(models,ratios,readout) in enumerate(mixes):
        state={key:sum(weight*m[key] for weight,m in zip(ratios,models)) for key in plain}
        state['token.weight'][:,18:37]=readout['token.weight'][:,18:37]
        net=ClockDistilledPolicy(np.loadtxt(BASE,delimiter=',').shape).cuda().eval()
        net.load_state_dict(state)
        rows=evaluate(net,pool,DEV,512)
        entry=dict(step=i+1,mean=float(np.mean([r['score'] for r in rows])),paired=pair(rows,base))
        log['curve'].append(entry)
        if entry['mean']>best:
            best=entry['mean']
            log['best']=entry
            checkpoint(net,folder/'best.pt','combined',i+1)
    log['complete']=True
    publish(folder/'curve.json',log)


def compare(pool,names):
    control=evaluation(pool,PARENT,SELECT,1536)
    choices={}
    for name in names:
        log=read(ROOT/name/'curve.json')
        assert log['complete'] and log['parent']==PARENT_HASH
        path=ROOT/name/'best.pt'
        rows=evaluation(pool,path,SELECT,1536)
        choices[name]=dict(sha256=digest(path),step=log['best']['step'],stats=stats(rows),paired=pair(rows,control))
    name=max(choices,key=lambda k:choices[k]['stats']['mean'])
    selection=dict(seed=SELECT,n=1536,choices=choices,winner=name,sha256=choices[name]['sha256'])
    freeze(ROOT/'selection.json',selection)
    path=ROOT/'best.pt'
    tmp=path.with_suffix('.tmp')
    shutil.copyfile(ROOT/name/'best.pt',tmp)
    if digest(tmp)!=selection['sha256']:
        raise ValueError('Selected weights changed during publication')
    tmp.replace(path)
    assert digest(path)==selection['sha256'] and digest(REF)==REF_HASH
    tests={k:evaluation(pool,p,TEST,4096) for k,p in [('averaged',PARENT),('trajectory',REF),('distilled',path)]}
    summaries={}
    for k,rows in tests.items():
        behavior={m:float(np.mean([r[m] for r in rows])) for m in
                  ('delivered','finish_last10','bonus_points','prep_beyond_open_demand','wait_s','fresh_returns','reentry_returns')}
        summaries[k]=dict(**stats(rows),behavior=behavior,wrong=sum(int(r['wrong']) for r in rows))
    report=dict(seed=TEST,n=4096,winner=name,sha256=digest(path),models=summaries,
                paired={k:pair(tests['distilled'],tests[k]) for k in ('averaged','trajectory')})
    publish(ROOT/'result.json',report)
    print(name,report['paired'],flush=True)


def diagnose(parts):
    data=records(parts,parts,all_terminal=True)
    ref=read(ROOT/'selection.json')
    assert digest(ROOT/'best.pt')==ref['sha256']
    net=saved(ROOT/'best.pt')
    held=np.flatnonzero(data['seed']%13==0)
    buckets={}
    first_slice_changes=[]
    with torch.inference_mode():
        for at in range(0,len(held),256):
            ix=held[at:at+256]
            s,x,a=(torch.as_tensor(data[k][ix],device='cuda') for k in ('state','x','ids'))
            moves=net(s,x.float(),a)[0].argmax(1).cpu().numpy()
            for row,move in zip(ix,moves):
                parent=data['options'][row,0]
                ids=data['ids'][row]
                def category(id_):
                    if id_<28:
                        return 'target_order'
                    return 'start_prep' if id_<=30 else {31:'wait',32:'return',33:'slice'}[id_]
                if data['first_slice'][row]:
                    group='before_first_slice'
                elif ids[parent] in (32,33):
                    group='other_board'
                else:
                    group='inventory'
                stage='closing' if data['frame'][row]>=END_FRAME-36*60 else 'early_mid'
                key=stage+'_'+group
                b=buckets.setdefault(key,dict(roots=0,changed=0,unmeasured=0,paired_gains=[],moves={}))
                b['roots']+=1
                if move==parent:
                    continue
                b['changed']+=1
                name=category(ids[parent])+'->'+category(ids[move])
                b['moves'][name]=b['moves'].get(name,0)+1
                branch=np.flatnonzero(data['options'][row]==move)
                if len(branch):
                    diff=data['returns'][row,branch[0]]-data['returns'][row,0]
                    b['paired_gains'].append(float(np.nanmean(diff)))
                    if data['first_slice'][row]:
                        first_slice_changes.append(dict(seed=int(data['seed'][row]),frame=int(data['frame'][row]),
                               seconds_left=float(data['state'][row,0,0]*180),
                               fish=int(data['state'][row,0,7:14].argmax()),
                               newly_trimmed=bool(data['state'][row,0,39]),
                               parent_action=int(ids[parent]),student_action=int(ids[move]),
                               paired_terminal_gains=diff.tolist()))
                else:
                    b['unmeasured']+=1
    for b in buckets.values():
        gain=b.pop('paired_gains')
        b['covered_changes']=len(gain)
        b['mean_terminal_advantage_on_covered_changes']=float(np.mean(gain)) if gain else None
    publish(ROOT/'held-out-decisions.json',dict(checkpoint=ref['sha256'],games=len(np.unique(data['seed'][held])),
             roots=len(held),groups=buckets,first_slice_changes=first_slice_changes))


def audit(pool,parts,terminal_parts,all_terminal=False):
    data=records(parts)
    n=parts*GAMES
    seeds=list(range(TRAIN,TRAIN+n))
    # The last batch may contain extra games; discard the padding.
    rows=evaluation(pool,PARENT,TRAIN,128*((n+127)//128))[:n]
    marks=[read(ROOT/'search'/f'part-{i:03d}.json') for i in range(parts)]
    searched=[dict(seed=s,score=v) for s,v in zip(seeds,[v for m in marks for v in m['scores']])]
    idx=[i for i,s in enumerate(seeds) if s%13==0]
    hold=pair([searched[i] for i in idx],[rows[i] for i in idx])
    counts={k:sum(m[k] for m in marks) for k in ('roots','anchors','screen','confirm','decisions','changes','first_slice','terminal')}
    gains=distill_targets(data)['priority']
    report=dict(games=n,**counts,part_seconds=[m['seconds'] for m in marks],
            paired=pair(searched,rows),holdout=hold,search_mean=stats(searched)['mean'],base_mean=stats(rows)['mean'],
            above_10=int((gains>10).sum()),above_30=int((gains>30).sum()))
    if all_terminal:
        trajectory=evaluation(pool,REF,TRAIN,128*((n+127)//128))[:n]
        report['search_vs_trajectory_on_same_games']=pair(searched,trajectory)
        report['trajectory_mean']=stats(trajectory)['mean']
    if terminal_parts:
        updated=records(parts,terminal_parts,all_terminal=all_terminal)
        checks=updated['remeasured']&(updated['action']!=updated['options'][:,0])
        ix=np.flatnonzero(checks)
        opt=(updated['options'][ix]==updated['action'][ix,None]).argmax(1)
        take=lambda d:np.nanmean(d['returns'][ix,opt]-d['returns'][ix,0],axis=1)
        actual=take(updated)
        folders=('terminal','terminal-rest') if all_terminal else ('terminal',)
        meta=[read(ROOT/folder/f'part-{i:03d}.json') for folder in folders for i in range(terminal_parts)]
        report['early_terminal_check']=dict(roots=sum(m['roots'] for m in meta),branches=sum(m['branches'] for m in meta),
                decisions=sum(m['decisions'] for m in meta),unique_replayed_games=terminal_parts*GAMES,
                changes=len(ix),estimated_mean=float(take(data).mean()),terminal_mean=float(actual.mean()),
                positive=int(sum(actual>0)),tied=int(sum(actual==0)),negative=int(sum(actual<0)))
    stem='audit-all' if all_terminal else 'audit'
    publish(ROOT/f'{stem}-{parts}.json',report)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('clock','whole','exact','terminal-all','archive','mirror','gain','combine','compare','audit','diagnose'))
    parser.add_argument('--parts',type=int,default=16)
    parser.add_argument('--steps',type=int,default=2048)
    parser.add_argument('--terminal-parts',type=int,default=0)
    parser.add_argument('--all-terminal',action='store_true',help='Audit both sets of terminal confirmations')
    parser.add_argument('--names',nargs='+')
    args=parser.parse_args()
    protocol()
    pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
    torch.set_num_threads(1)
    try:
        if args.mode=='compare':
            compare(pool,args.names or read(ROOT/'evaluation-plan.json')['candidates'])
        elif args.mode=='audit':
            audit(pool,args.parts,args.terminal_parts,args.all_terminal)
        elif args.mode=='gain':
            fit_gain(pool,args.parts,args.terminal_parts,args.steps)
        elif args.mode=='combine':
            combine(pool,args.parts)
        elif args.mode=='diagnose':
            diagnose(args.parts)
        else:
            fit(pool,args.mode,args.parts,args.steps,args.terminal_parts)
    finally:
        pool.close()
