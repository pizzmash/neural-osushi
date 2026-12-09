"""Train same-size policies from a fresh initialization in the expanded environment."""
import argparse
import hashlib
import json
import shutil
import time

import numpy as np
from token_rollout import BASE, Pool
from planning_env import OUT
from train_tokens import learn, make_agent, write
from full_trim_ppo import evaluate
from search_report import pair, stats

RUN = OUT/'fresh-trim'
GUIDE = OUT/'search-v1/round4-soft/best.pt'
GUIDE_HASH = 'c1c0f6719f0176c2c4e52aadb65ee8954670c64b102002322dd223ec8ea8e2ec'
REF = OUT/'preserved-trim/fallback.pt'
REF_HASH = 'b660292d59ab97e33bc05e2f9a1a4b0a9519be3db353ff58d01238a422b254bf'
DEV, SELECT, TEST = 68100000, 68200000, 68300000
BATCH = 128


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fresh():
    from fresh_trim_policy import FreshPolicy
    return FreshPolicy(np.loadtxt(BASE,delimiter=',').shape).cuda()


def saved(path):
    import torch
    ck=torch.load(path,map_location='cpu')
    if ck['arch']=='preserved-trajectory':
        from preserved_policy import PreservedPolicy
        assert digest(path)==REF_HASH
        net=PreservedPolicy(np.loadtxt(BASE,delimiter=','),**ck['settings']).cuda()
    else:
        from fresh_trim_policy import fresh_class
        net=fresh_class(ck['arch'])(np.loadtxt(BASE,delimiter=',').shape).cuda()
        if ck['arch']=='fresh-trim-gain':
            net.threshold=ck['threshold']
    net.load_state_dict(ck['state'])
    return net.eval()


def checkpoint(net,path,stage,step):
    import torch
    temp=path.with_suffix('.tmp')
    torch.save(dict(arch='fresh-trim',state=net.state_dict(),forecast=False,stage=stage,step=step),temp)
    temp.replace(path)


def guide_logits(teacher,s,x,a):
    old=s.clone()
    old[:,:,38:]=0
    old[:,0,37]=0
    return teacher(old,x,a)[0]


def first_cut(s):
    return (s[:,0,7:9].sum(1)>0) & (s[:,0,38]==0)


def demo_agent(teacher,student,share,torch,uniform_first=1.):
    @torch.inference_mode()
    def decide(state,rows,ids):
        s,x,a=[torch.as_tensor(v,device='cuda') for v in (state,rows,ids)]
        guide=guide_logits(teacher,s,x,a)
        z,_=student(s,x,a)
        imitation=torch.rand(len(s),device=s.device)>=share
        choices=torch.where(imitation,guide.argmax(1),z.softmax(1).multinomial(1)[:,0])
        # Behavior coverage only. Neither a uniform nor a forced-cut target
        # supervises the new decision; paired score differences supply its labels.
        new=(a>=0).float().multinomial(1)[:,0]
        if uniform_first<1.:
            new=torch.where(torch.rand(len(s),device=s.device)<uniform_first,new,z.softmax(1).multinomial(1)[:,0])
        choices=torch.where(first_cut(s),new,choices)
        return choices.cpu().numpy(),None,None
    return decide


def branch_loss(net,data,rng,torch,n=128):
    ix=rng.integers(0,len(data['gain']),n)
    z,_=net(data['state'][ix],data['x'][ix],data['ids'][ix])
    k=torch.arange(n,device=z.device)
    difference=z[k,data['alternative'][ix]]-z[k,data['ordinary'][ix]]
    gain=data['gain'][ix]
    uncertainty=data['se'][ix]
    target=torch.sigmoid(gain/32)
    weight=(gain.abs()/(gain.abs()+uncertainty+10)).detach()
    return (weight*torch.nn.functional.binary_cross_entropy_with_logits(difference,target,reduction='none')).mean()


def imitate(net,teacher,opt,frames,branches,rng,torch,guide_value=False):
    n=max(int(f['ids'].max()) for f in frames)+1
    remaining=np.zeros(n)
    for f in reversed(frames):
        i=f['ids']
        remaining[i]+=f['reward'][i]
        f['ret']=remaining[i].astype(np.float32)
    data={k:torch.as_tensor(np.concatenate([f[k] for f in frames]),device='cuda')
          for k in ('state','x','actions','ret')}
    visited=first_cut(data['state'])
    losses=[]
    with torch.no_grad():
        old=data['state'].clone()
        old[:,:,38:]=0
        old[:,0,37]=0
        outputs=[teacher(s,x,a) for s,x,a in zip(old.split(384),data['x'].split(384),data['actions'].split(384))]
        targets=torch.cat([z.softmax(1) for z,_ in outputs])
        if guide_value:
            v=torch.cat([v for _,v in outputs])
            data['ret']=torch.where(visited,data['ret'],.7*v+.3*data['ret'])
    for _ in range(2):
        for ix in np.array_split(rng.permutation(len(visited)),int(np.ceil(len(visited)/384))):
            z,v=net(data['state'][ix],data['x'][ix],data['actions'][ix])
            common=~visited[ix]
            ce=-(targets[ix]*z.log_softmax(1)).sum(1)
            actor=(common*ce).sum()/common.sum().clamp_min(1)
            value=torch.nn.functional.smooth_l1_loss(v,data['ret'][ix])
            loss=actor+.12*value+.25*branch_loss(net,branches,rng,torch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),.8)
            opt.step()
            losses.append(torch.stack([actor.detach(),value.detach()]))
    return len(visited),torch.stack(losses).mean(0).tolist()


def load_branches(torch):
    with np.load(RUN/'branches.npz') as src:
        return {k:torch.as_tensor(src[k],device='cuda') for k in
                ('state','x','ids','gain','se','ordinary','alternative')}


def train(pool,mode,initial=None,updates=None):
    import torch
    from offline_model import load_direct
    settings={
        'scratch': (67800000,72831,0,96,.00020),
        'guided': (67900000,84931,40,192,.00012),
        'refine': (68000000,75139,0,192,.000035),
        'scratch-long': (68700000,13857,0,192,.00012),
        'curriculum': (69500000,26319,24,144,.000075),
    }
    start_seed,seed,demos,max_updates,lr=settings[mode]
    temperature=.70 if mode=='refine' else .85 if mode=='curriculum' else 1.
    if updates is not None:
        max_updates=updates
    root=RUN/mode
    root.mkdir(parents=True,exist_ok=True)
    if (root/'curve.json').exists():
        raise FileExistsError(root/'curve.json')
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net=saved(initial) if initial else fresh()
    initial_weights={k:p.detach().clone() for k,p in net.named_parameters()}
    optimizer=torch.optim.AdamW(net.parameters(),lr=.00035 if demos else lr,weight_decay=.0001)
    assert all(p.requires_grad for p in net.parameters())
    teacher=branches=None
    if demos:
        assert digest(GUIDE)==GUIDE_HASH
        teacher=load_direct(GUIDE,'cuda')
        branches=load_branches(torch)
    begin=time.monotonic()
    log=dict(mode=mode,train_seed=start_seed,initial=str(initial.relative_to(OUT)) if initial else 'random',
             initialization_seed=seed,params=sum(p.numel() for p in net.parameters()),lr=lr,temperature=temperature,
             teacher=GUIDE_HASH if demos else None,device=torch.cuda.get_device_name(),curve=[],dev=[])
    best=-float('inf')
    def validate(phase,step):
        nonlocal best
        rows=evaluate(net,pool,DEV,256)
        mean=float(np.mean([r['score'] for r in rows]))
        rec=dict(phase=phase,step=step,mean=mean,mean_wait_s=float(np.mean([r['wait_s'] for r in rows])),
                 fresh_returns=int(sum(r['fresh_returns'] for r in rows)),p05=float(np.quantile([r['score'] for r in rows],.05)))
        if mean>best:
            best=mean
            checkpoint(net,root/'best.pt',phase,step)
            log['best']=rec
        if phase=='ppo' and step%32==0:
            checkpoint(net,root/f'ppo-{step}.pt',phase,step)
        log['dev'].append(rec)
        print(mode,phase,step,round(mean,2),'best',round(best,2),flush=True)
    validate('initial',0)
    for k in range(1,demos+max_updates+1):
        it=k-demos
        demo=it<=0
        if it==1:
            optimizer=torch.optim.AdamW(net.parameters(),lr=lr,weight_decay=.0001)
        if demo:
            uniform=1.-.88*k/demos if mode=='curriculum' else 1.
            actor=demo_agent(teacher,net,.05+.20*k/demos,torch,uniform)
        else:
            actor=make_agent(net,'cuda','sample',None,torch,temperature=temperature)
        tick=time.monotonic()
        ids=range(start_seed+(k-1)*pool.n,start_seed+k*pool.n)
        metrics,frames=pool.run(ids,False,actor,True)
        if demo:
            count,loss=imitate(net,teacher,optimizer,frames,branches,rng,torch,mode=='curriculum')
        else:
            count,loss=learn(net,optimizer,frames,rng,None,'cuda',torch,False,temperature=temperature)
        del frames
        phase='demo' if demo else 'ppo'
        step=k if demo else it
        log['curve'].append(dict(phase=phase,step=step,games=pool.n,decisions=count,score=float(metrics[:,0].mean()),
                       fresh_returns=int(metrics[:,-3].sum()),revisit_returns=int(metrics[:,-1].sum()),
                       seconds=time.monotonic()-tick,actor_loss=loss[0],value_loss=loss[1]))
        check= step in (1,8,16) or step%16==0 or (demo and k==demos) or (not demo and it==max_updates)
        if check:
            validate(phase,step)
        log['seconds']=time.monotonic()-begin
        write(root/'curve.json',log)
        if (mode in ('refine','scratch-long','curriculum') and it>=96 and check and
                max(r['mean'] for r in log['dev'][-4:])<best-3):
            break
    log['weight_changes_l2']={name:float((initial_weights[name]-p.detach()).norm()) for name,p in net.named_parameters()}
    log['complete']=True
    write(root/'curve.json',log)


def comparison(pool,names,screen_only=False):
    import torch
    candidates=[]
    for name in names:
        root=RUN/name
        log=json.loads((root/'curve.json').read_text())
        assert log['complete']
        candidates.append(root/'best.pt')
    reference=saved(REF)
    cache=RUN/'selection-cache'
    cache.mkdir(exist_ok=True)
    ref_path=cache/f'{REF_HASH}.json'
    if ref_path.exists():
        select_ref=json.loads(ref_path.read_text())
    else:
        select_ref=evaluate(reference,pool,SELECT,1024)
        write(ref_path,select_ref)
    assert [r['seed'] for r in select_ref]==list(range(SELECT,SELECT+1024))
    if not (RUN/'dev-reference.json').exists():
        write(RUN/'dev-reference.json',stats(evaluate(reference,pool,DEV,256)))
    selection=[]
    measured={}
    for path in candidates:
        weights=hashlib.sha256()
        for key,tensor in sorted(torch.load(path,map_location='cpu')['state'].items()):
            weights.update(key.encode())
            weights.update(tensor.contiguous().numpy().tobytes())
        identity=weights.hexdigest()
        name=path.relative_to(RUN).as_posix()
        if identity not in measured:
            summary=cache/f'{identity}.json'
            if summary.exists():
                entry=json.loads(summary.read_text())
                assert (entry['seed'],entry['n'],entry['reference'])==(SELECT,1024,REF_HASH)
                metrics=entry['metrics']
            else:
                records=evaluate(saved(path),pool,SELECT,1024)
                metrics=dict(paired=pair(records,select_ref),stats=stats(records))
                write(summary,dict(seed=SELECT,n=1024,reference=REF_HASH,weights=identity,metrics=metrics))
            measured[identity]=(name,metrics)
        first_name,metrics=measured[identity]
        selection.append(dict(model=name,sha256=digest(path),weights=identity,
                              identical_to=first_name if name!=first_name else None,**metrics))
    if screen_only:
        return
    winner=max(selection,key=lambda r:r['paired']['delta'])
    write(RUN/'selection.json',dict(seed=SELECT,n=1024,winner=winner,candidates=selection))
    dest=RUN/'best.pt'
    shutil.copyfile(RUN/winner['model'],dest)
    assert digest(dest)==winner['sha256']
    measurements={}
    for name,model in [('trajectory',reference),('fresh',saved(dest))]:
        records=evaluate(model,pool,TEST,4096)
        write(RUN/f'test-{name}.json',records)
        measurements[name]=records
    summaries={}
    for k,data in measurements.items():
        means={f:float(np.mean([r[f] for r in data])) for f in
               ('wait_s','delivered','bonus_points','prep','fresh_returns','reentry_returns','long_waits')}
        summaries[k]=dict(**stats(data),behavior=means,wrong=sum(r['wrong'] for r in data))
    diff=pair(measurements['fresh'],measurements['trajectory'])
    write(RUN/'result.json',dict(seed=TEST,n=4096,models=summaries,paired=diff,checkpoint=winner,
                                 simulator_improvement=diff['ci'][0]>0))
    print('Test',summaries['fresh']['mean'],diff,flush=True)


def ablation(pool):
    import torch
    class RequireFirstSlice(torch.nn.Module):
        def __init__(self,model):
            super().__init__()
            self.model=model

        def forward(self,state,rows,actions):
            z,v=self.model(state,rows,actions)
            blocked=first_cut(state)[:,None] & (actions==32)
            return z.masked_fill(blocked,-10000.),v

    selected=json.loads((RUN/'selection.json').read_text())['winner']
    assert digest(RUN/'best.pt')==selected['sha256']
    model=saved(RUN/'best.pt')
    seed=68500000
    unrestricted=evaluate(model,pool,seed,2048)
    forced=evaluate(RequireFirstSlice(model),pool,seed,2048)
    assert not any(r['fresh_returns'] or r['reentry_returns'] for r in forced)
    write(RUN/'ablation.json',dict(seed=seed,sha256=selected['sha256'],unrestricted=stats(unrestricted),
          force_first_slice=stats(forced),paired=pair(unrestricted,forced),
          fresh_returns=int(sum(r['fresh_returns'] for r in unrestricted)),
          reopen_returns=int(sum(r['reentry_returns'] for r in unrestricted))))


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('mode',choices=('scratch','scratch-long','guided','curriculum','refine','screen','compare','ablate','reference'))
    cli.add_argument('--from-arm',choices=('scratch','guided','scratch-long','search-fit','self-fit','averaged'))
    cli.add_argument('--updates',type=int)
    cli.add_argument('--arms',nargs='+',default=['scratch','guided','refine'])
    args=cli.parse_args()
    if bool(args.from_arm)!=(args.mode in ('refine','scratch-long')):
        cli.error('Refinement requires a fresh-trained starting arm')
    if args.mode=='scratch-long' and args.from_arm!='scratch':
        cli.error('The pure PPO continuation starts from the pure PPO arm')
    RUN.mkdir(exist_ok=True)
    pool=Pool(BATCH,6,trim_decisions=True,preserve_parent=True)
    try:
        import torch
        torch.set_num_threads(1)
        if args.mode in ('screen','compare'):
            comparison(pool,args.arms,args.mode=='screen')
        elif args.mode=='reference':
            write(RUN/'dev-reference.json',stats(evaluate(saved(REF),pool,DEV,256)))
        elif args.mode=='ablate':
            ablation(pool)
        else:
            train(pool,args.mode,RUN/args.from_arm/'best.pt' if args.from_arm else None,args.updates)
    finally:
        pool.close()
