"""Conservative distillation of paired rollout evidence into a single expanded policy."""
import argparse
from collections import Counter, defaultdict
import shutil
import time

import numpy as np
import torch
from torch.nn import functional as F

from expanded_strategy_study import mean, mix_weights, scores
from fresh_trim_train import Pool, saved, checkpoint
from offline_eval import freeze
from paired_policy_search import (OUT, PARENT, REF, SHARDS, FIRST, BATCH, DRAWS,
                                  DEV, SELECT, TEST, protocol, checked_shard)
from search_core import publish, digest
from search_report import read, pair, stats


def dataset(held_out):
    parent = protocol()
    pieces = defaultdict(list)
    for index in range(SHARDS):
        if (index % 8 == 7) != held_out:
            continue
        path, _ = checked_shard(index, parent)
        with np.load(path) as part:
            first = FIRST + BATCH*index
            for name in ('seed','anchor_seed'):
                assert np.all((part[name]>=first) & (part[name]<first+BATCH))
            for name in part.files:
                if name != 'scores':
                    pieces[name].append(part[name])
    data = {k:np.concatenate(v) for k,v in pieces.items()}
    assert np.array_equal(data['logits'].argmax(1), data['options'][:,0])
    assert np.isfinite(data['returns'][data['options']>=0]).all()
    return data


def evidence(data, width):
    # Both halves must independently prefer the same direction for each pair.
    # Subtract one paired standard error before deciding how far to move the logits.
    draws = data['returns'][:,:width].astype(float)
    valid = data['options'][:,:width]>=0
    delta = np.nan_to_num(draws-draws[:,:1])
    left, right = np.split(delta, 2, axis=2)
    consistent = (left.mean(2)*right.mean(2)>0) & valid
    confidence = np.maximum(abs(delta.mean(2))-delta.std(2,ddof=1)/np.sqrt(DRAWS)-3, 0)
    confidence *= consistent
    signed = np.sign(delta.mean(2))*confidence
    return signed.astype('f')


def clustered(values, seeds):
    # Several time bands from one seed can share a common prefix or outcome.
    groups, index = np.unique(seeds,return_inverse=True)
    if not len(groups):
        return dict(roots=0,games=0)
    totals = np.bincount(index,weights=values)
    counts = np.bincount(index)
    rng = np.random.default_rng(94751)
    means = []
    for _ in range(50):
        draw = rng.integers(len(groups),size=(100,len(groups)))
        means.extend(totals[draw].sum(1)/counts[draw].sum(1))
    return dict(roots=len(values),games=len(groups),mean=float(np.mean(values)),
                ci=np.quantile(means,[.025,.975]).tolist())


def search_quality(raw):
    # Use separate draws for action selection and for its measured gain.
    left,right = (x.mean(2) for x in np.split(raw['returns'].astype(float),2,axis=2))
    pair_choice = left[:,:2].argmax(1)
    best = np.nanargmax(left,axis=1)
    index = np.arange(len(best))
    gain = right[index,best]-right[:,0]
    pair_gain = right[index,pair_choice]-right[:,0]
    seeds = raw['seed']
    first,second = np.take_along_axis(raw['ids'],raw['options'][:,:2],axis=1).T
    serve = (first<28)&(second<28)
    board = raw['state'][:,0,6]>0
    masks = dict(same_fish_other_order=serve&(first//4==second//4),
                 different_fish=serve&(first//4!=second//4),
                 prep_or_wait=~serve&~board,board=board,
                 late=raw['frame']>=9300,earlier=raw['frame']<9300,
                 visited_by_parent=raw['source']==0,visited_by_trajectory=raw['source']==1)
    return dict(trajectory_only=clustered(right[:,1]-right[:,0],seeds),
                pair=clustered(pair_gain,seeds),three=clustered(gain,seeds),
                third_increment=clustered(gain-pair_gain,seeds),
                selected=np.bincount(best,minlength=3).tolist(),
                groups={k:clustered(gain[m],seeds[m]) for k,m in masks.items()})


def describe_collection():
    parent = protocol()
    totals = Counter()
    for index in range(SHARDS):
        _,meta = checked_shard(index,parent)
        for k in ('games','disagreements','roots','anchors','branches','decisions'):
            totals[k] += meta[k]
    return dict(totals)


def as_tensors(data):
    names = ('state','x','ids','logits','options','anchor_state','anchor_x','anchor_ids','anchor_logits')
    return {name:torch.as_tensor(data[name],device='cuda') for name in names}


def agreement_loss(net, data, ix):
    # Conserve the full distribution and protect even narrow first/second margins.
    z = net(data['anchor_state'][ix],data['anchor_x'][ix],data['anchor_ids'][ix])[0]
    prior = data['anchor_logits'][ix]
    top = prior.topk(2,dim=1)
    floor = (top.values[:,0]-top.values[:,1]).clamp(max=.3)
    first = top.indices[:,:1]
    runner_up = z.scatter(1,first,-10000.).amax(1)
    margin = z.gather(1,first).flatten()-runner_up
    return F.kl_div(z.log_softmax(1),prior.softmax(1),reduction='batchmean') + .25*F.relu(floor-margin).square().mean()


def train(pool, raw, data, name, width, strength, seed):
    folder = OUT/name
    folder.mkdir(parents=True, exist_ok=True)
    curve = folder/'curve.json'
    if curve.exists() and read(curve).get('complete'):
        meta = read(curve)
        assert meta['parent']==digest(PARENT) and meta['sha256']==digest(folder/'best.pt')
        return folder/'best.pt'
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = saved(PARENT)
    assert sum(p.numel() for p in net.parameters())==98146
    net.critic.requires_grad_(False)
    opt = torch.optim.AdamW((p for p in net.parameters() if p.requires_grad),lr=.000016,weight_decay=0.)
    signs = evidence(raw,width)
    better = np.flatnonzero((signs>0).any(1))
    keep = np.flatnonzero((signs<0).any(1) & ~(signs>0).any(1))
    unsure = np.flatnonzero(~(signs!=0).any(1))
    assert min(len(better),len(keep),len(unsure))>0
    # A proposed action can earn a bounded change relative to the frozen parent.
    # Unmeasured candidates and tied draws keep their old target logits.
    change = torch.as_tensor(signs,device='cuda')
    columns = data['options'][:,:width].long().clamp_min(0)
    desired = strength * torch.tanh(change / 28.)
    target = data['logits'].scatter_add(1,columns,desired).softmax(1)
    base = scores(pool,PARENT,DEV,1024)
    report = dict(parent=digest(PARENT),name=name,width=width,strength=strength,seed=seed,
                  roots=len(signs),improve=len(better),protect=len(keep),uncertain=len(unsure),
                  anchors=len(data['anchor_ids']),development=mean(base),curve=[],complete=False)
    best = -np.inf
    recent = []
    start = time.monotonic()
    for step in range(1,1281):
        ix = np.r_[rng.choice(better,80),rng.choice(keep,64),rng.choice(unsure,112)]
        z = net(data['state'][ix],data['x'][ix],data['ids'][ix])[0]
        loss = F.kl_div(z.log_softmax(1),target[ix],reduction='batchmean')
        # Compare changes to the parent's margins rather than replacing the action.
        moved = (z-data['logits'][ix]).gather(1,columns[ix])
        measured = (change[ix,1:]!=0).float()
        error = F.smooth_l1_loss(moved[:,1:]-moved[:,:1],desired[ix,1:],reduction='none')
        loss += .06*(measured*error).sum()/measured.sum().clamp_min(1)
        anchors = rng.integers(len(data['anchor_ids']),size=256)
        loss += 1.5*agreement_loss(net,data,anchors)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),.65)
        opt.step()
        if step not in (32,96,256,640,1280):
            continue
        path = folder/f'point-{step}.pt'
        checkpoint(net,path,name,step)
        recent.append(path)
        candidate = folder/f'average-{step}.pt'
        sources = [PARENT]+recent[-3:]
        mix_weights(candidate,sources,[1]*len(sources),step)
        current = scores(pool,candidate,DEV,1024)
        value = mean(current)
        if value>best:
            shutil.copy2(candidate,folder/'best.pt')
            best = value
            report['best_step'] = step
        report['curve'].append(dict(step=step,mean=value,vs_parent=pair(current,base),
                                    elapsed_s=time.monotonic()-start))
        print(name,step,'mean',value,'delta',value-mean(base),flush=True)
        publish(curve,report)
        if step>=640 and report['best_step']<=96 and value<mean(base)-3:
            break
    report.update(complete=True,sha256=digest(folder/'best.pt'))
    publish(curve,report)
    return folder/'best.pt'


def choose(pool, paths):
    lock = OUT/'selection.json'
    if lock.exists():
        assert digest(OUT/'candidate.pt')==read(lock)['sha256']
        return
    base = scores(pool,PARENT,SELECT,4096)
    rows = {key:scores(pool,f,SELECT,4096) for key,f in paths.items()}
    best = max(rows,key=lambda key:mean(rows[key]))
    shutil.copy2(paths[best],OUT/'candidate.pt')
    result = dict(winner=best,sha256=digest(OUT/'candidate.pt'),parent=digest(PARENT),
                  base_mean=mean(base),selection={
                      k:dict(mean=mean(v),vs_parent=pair(v,base),sha256=digest(paths[k])) for k,v in rows.items()})
    publish(lock,result)
    print('Locked',best,result['selection'][best],flush=True)


@torch.inference_mode()
def audit_candidate():
    selection = read(OUT/'selection.json')
    assert digest(OUT/'candidate.pt')==selection['sha256']
    raw = dataset(True)
    data = as_tensors(raw)
    candidate = saved(OUT/'candidate.pt')
    parent = saved(PARENT)

    def actions(net,prefix):
        batches = [data[prefix+k].split(256) for k in ('state','x','ids')]
        return torch.cat([net(*batch)[0].argmax(1) for batch in zip(*batches)]).cpu().numpy()

    prior = raw['options'][:,0]
    current = actions(candidate,'')
    assert np.array_equal(actions(parent,''),prior)
    anchor = raw['anchor_logits'].argmax(1)
    assert np.array_equal(actions(parent,'anchor_'),anchor)
    anchor_changes = actions(candidate,'anchor_')!=anchor
    measured = (raw['options']==current[:,None])
    coverage = measured.any(1)
    gain = raw['returns'].astype(float).mean(2)
    gap = gain[np.arange(len(current)),measured.argmax(1)]-gain[:,0]
    changed = (current!=prior)&coverage
    report = dict(sha256=selection['sha256'],collection=describe_collection(),
                  holdout=search_quality(raw),roots=len(prior),
                  changed=int((current!=prior).sum()),outside=int((~coverage).sum()),
                  switched_to_trajectory=int((current==raw['options'][:,1]).sum()),
                  switched_to_third=int((current==raw['options'][:,2]).sum()),
                  changed_gain=clustered(gap[changed],raw['seed'][changed]),
                  measured_gain=clustered(gap[coverage],raw['seed'][coverage]),
                  agreements=len(anchor),agreement_changes=int(anchor_changes.sum()))
    publish(OUT/'audit.json',report)
    print('Held out',report['changed_gain'],'agreement drift',report['agreement_changes'],len(anchor),flush=True)


def trajectory_outcomes(results, sha256):
    # Group after evaluation only. Conditioning on a prior loss biases score gains.
    new, old, ref = (results[k] for k in ('candidate','expanded_mc','trajectory'))
    seeds = [r['seed'] for r in new]
    assert seeds == [r['seed'] for r in old] == [r['seed'] for r in ref]
    a,b,c = (np.array([r['score'] for r in rows]) for rows in (new,old,ref))
    groups = {}
    for name,mask in [('parent_lost',b<c),('parent_tied',b==c),('parent_won',b>c)]:
        diff = (a-c)[mask]
        groups[name] = dict(n=len(diff),candidate_won=int((diff>0).sum()),
                            candidate_tied=int((diff==0).sum()),candidate_lost=int((diff<0).sum()),
                            mean_delta_vs_expanded=float((a-b)[mask].mean()) if len(diff) else None)
    return dict(sha256=sha256,seeds=[seeds[0],seeds[-1]],grouped_by_parent_vs_trajectory=groups)


def test(pool):
    selection = read(OUT/'selection.json')
    assert selection['sha256']==digest(OUT/'candidate.pt') and selection['parent']==digest(PARENT)
    paths = dict(candidate=OUT/'candidate.pt',expanded_mc=PARENT,trajectory=REF)
    results = {k:scores(pool,v,TEST,8192) for k,v in paths.items()}
    behavior = {}
    for name, rows in results.items():
        behavior[name] = dict(wrong=int(sum(r['wrong'] for r in rows)),
                              long_wait_rate=float(np.mean([r['long_waits']>0 for r in rows])),
                              **{key:float(np.mean([r[key] for r in rows])) for key in
                                 ('wait_s','delivered','bonus_points','prep_beyond_open_demand',
                                  'fresh_returns','reentry_returns','finish_last10')})
    paired = {k:pair(results['candidate'],results[k]) for k in ('expanded_mc','trajectory')}
    report = dict(**selection,test_first=TEST,test={k:stats(rows) for k,rows in results.items()},
                  vs=paired,behavior=behavior,
                  baseline_change_supported=paired['expanded_mc']['ci'][0]>0)
    publish(OUT/'trajectory-outcomes.json',trajectory_outcomes(results,selection['sha256']))
    publish(OUT/'result.json',report)
    print('Final',paired,flush=True)


def confirmation(pool):
    # The selection cohort showed a gap of about one point. Confirm the already
    # locked comparison on a separately reported cohort with a narrower interval.
    first, count = 96000000, 16384
    lock = read(OUT/'selection.json')
    assert lock['sha256']==digest(OUT/'candidate.pt') and lock['parent']==digest(PARENT)
    freeze(OUT/'confirmation-protocol.json',dict(first=first,count=count,
           candidate=lock['sha256'],parent=lock['parent'],metric='paired score, no model selection'))
    games = {}
    for name,path in [('candidate',OUT/'candidate.pt'),('expanded_mc',PARENT)]:
        games[name] = []
        for start in range(first,first+count,4096):
            games[name].extend(scores(pool,path,start,4096))
            print('Confirmation',name,len(games[name]),flush=True)
    report = dict(first=first,sha256=lock['sha256'],parent=lock['parent'],
                  models={k:stats(v) for k,v in games.items()},
                  paired=pair(games['candidate'],games['expanded_mc']))
    publish(OUT/'confirmation.json',report)
    print('Independent confirmation',report['paired'],flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm',action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    protocol()
    pool = Pool(128,6,trim_decisions=True,preserve_parent=True)
    try:
        if args.confirm:
            confirmation(pool)
            return
        if not (OUT/'selection.json').exists():
            raw = dataset(False)
            data = as_tensors(raw)
            choices = {}
            for arm,width,strength,seed in [('pair',2,1.25,911),('three',3,1.25,911),
                                            ('three-gentle',3,.65,1793)]:
                choices[arm] = train(pool,raw,data,arm,width,strength,seed)
            del data,raw
            torch.cuda.empty_cache()
            choose(pool,choices)
        if not (OUT/'audit.json').exists():
            audit_candidate()
        if not (OUT/'result.json').exists():
            test(pool)
    finally:
        pool.close()


if __name__=='__main__':
    main()
