"""Distill validated plan decisions into one-pass policies. No online search."""
import shutil
import time
import numpy as np
import torch
from torch.nn import functional as F
from phase4_eval import OUT, MODEL, ARMS, DEV, SELECT, protocol, pool, brief, evaluate
from phase4_data import KEYS,read,write,sha
from fresh_trim_train import saved,BASE
from fresh_trim_policy import fresh_class
from offline_eval import freeze

STEPS={'whole':(48,192,640),'local':(48,192,640),'focus':(48,192,640)}


def tensors(file):
    with np.load(OUT/file) as src:
        data={k:torch.as_tensor(src[k],device='cuda') for k in (*KEYS,'logits')}
        raw={k:src[k] for k in src.files if k not in data}
    if 'action' in raw:
        data['target']=(data['ids']==torch.as_tensor(raw['action'],device='cuda')[:,None]).long().argmax(1)
    return data,raw


def build(name):
    parent=saved(MODEL)
    if name=='whole':
        parent.critic.requires_grad_(False)
        return parent,'fresh-trim'
    arch='plan-'+name
    net=fresh_class(arch)(np.loadtxt(BASE,delimiter=',').shape).cuda().eval()
    net.load_state_dict(parent.state_dict())
    net.requires_grad_(False)
    with torch.no_grad():net.token.weight[:,18:37].zero_()
    net.token.weight.requires_grad_(True)
    return net,arch


@torch.no_grad()
def cache(net,d):
    rel,gates=[],[]
    for args in zip(*(d[k].split(384) for k in KEYS)):
        h,c=net.action_features(*args)
        z,_=net.outputs(*args,h,c)
        r,g=net.inputs(*args,h,z)
        assert torch.equal(net.correct(z,args[2],r,g),z)
        rel.append(r)
        gates.append(g)
    d['rel'],d['gates']=torch.cat(rel),torch.cat(gates)
    return (d['gates'].sum(1)>0).cpu().numpy()


def logits(net,d,idx,local):
    if local:
        return net.correct(*(d[k][idx] for k in ('logits','ids','rel','gates')))
    return net(*(d[k][idx] for k in KEYS))[0]


def preservation(z,p):
    b=torch.arange(len(z),device=z.device)
    k=p.argmax(1)
    delta=z[b,k]-z.scatter(1,k[:,None],-10000.).amax(1)
    v=p.topk(2,dim=1).values
    floor=(v[:,0]-v[:,1]).clamp(max=.30)
    return F.kl_div(z.log_softmax(1),p.softmax(1),reduction='batchmean')+.35*F.relu(floor-delta).square().mean()


def distill(z,p,target,local):
    b=torch.arange(len(z),device=z.device)
    incumbent=p.argmax(1)
    gap=(p[b,incumbent]-p[b,target]).detach()
    adjustment=(gap+.5).clamp(max=5.5 if local else 1.0)
    teacher=p.scatter_add(1,target[:,None],adjustment[:,None])
    achieved=(z[b,target]-z[b,incumbent])+gap
    return (F.kl_div(z.log_softmax(1),teacher.softmax(1),reduction='batchmean')+
            .1*F.smooth_l1_loss(achieved,adjustment))


@torch.no_grad()
def inspect(net,d,mask):
    ix=np.flatnonzero(mask)
    z=torch.cat([net(*(d[k][batch] for k in KEYS))[0] for batch in np.array_split(ix,(len(ix)+383)//384)])
    new=z.argmax(1)
    prior=d['logits'][ix].argmax(1)
    result=dict(n=len(ix),changed=int((new!=prior).sum()),agreement=float((new==prior).float().mean()))
    if 'target' in d:
        result['recovered']=int((new==d['target'][ix]).sum())
    return result


def save(net,arch,path,step,name):
    tmp=path.with_suffix('.tmp')
    torch.save(dict(arch=arch,state=net.state_dict(),forecast=False,stage='phase4-'+name,
                    step=step,parent_sha256=sha(MODEL)),tmp)
    tmp.replace(path)


def fit(p,name,base):
    dest=OUT/name
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/'curve.json'
    if file.exists() and read(file)['complete']:
        assert read(file)['best_sha']==sha(dest/'best.pt')
        return
    seed=382401+ARMS.index(name)
    torch.manual_seed(seed)
    rng=np.random.default_rng(seed)
    net,arch=build(name)
    local=name!='whole'
    examples,x=tensors('labels.npz')
    anchors,a=tensors('anchors.npz')
    eligible=cache(net,examples) if local else np.ones(len(x['seed']),bool)
    ordinary=cache(net,anchors) if local else np.ones(len(a['seed']),bool)
    held=x['seed']%7==0
    held_anchor=a['seed']%8==0
    train=np.flatnonzero(eligible & ~held)
    keep=np.flatnonzero(ordinary & ~held_anchor)
    assert len(train) and len(keep)
    weight=x['mass']*np.sqrt(np.clip(x['strength']/40,.5,4.))
    weight*=np.where(x['phase']==3,2.0,1.)*np.where(x['strict']>0,1.4,1.)
    prob=weight[train]/weight[train].sum()
    params=[v for v in net.parameters() if v.requires_grad]
    lr=.025 if local else .000012
    opt=torch.optim.AdamW(params,lr=lr,weight_decay=0.)
    doc=dict(name=name,seed=seed,parent=sha(MODEL),arch=arch,lr=lr,
             parameters=sum(v.numel() for v in net.parameters()),updated=1216 if local else sum(v.numel() for v in params),
             train=len(train),roots=len(set(x['seed'][train])),phase3=int((x['phase'][train]==3).sum()),
             anchors=len(keep),curve=[],loss=[],complete=False)
    print('fit',name,doc['train'],doc['phase3'],doc['anchors'],flush=True)
    start=time.monotonic()
    best=-np.inf
    elapsed=0.
    for step in range(1,max(STEPS[name])+1):
        ix=rng.choice(train,128,replace=True,p=prob)
        ax=rng.choice(keep,384,replace=True)
        z=logits(net,examples,ix,local)
        loss_d=distill(z,examples['logits'][ix],examples['target'][ix],local)
        loss_a=preservation(logits(net,anchors,ax,local),anchors['logits'][ax])
        loss=loss_d+(.4 if name=='focus' else 1.4 if local else 3.5)*loss_a
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,.65)
        opt.step()
        if step==1 or step%16==0:
            doc['loss'].append(dict(step=step,distill=float(loss_d.detach()),preserve=float(loss_a.detach())))
        if step not in STEPS[name]:continue
        elapsed+=time.monotonic()-start
        path=dest/f'step-{step}.pt'
        save(net,arch,path,step,name)
        check=saved(path)
        assert sum(v.numel() for v in check.parameters())==98146
        with torch.no_grad():
            args=[examples[k][:128] for k in KEYS]
            torch.testing.assert_close(net(*args)[0],check(*args)[0],rtol=0,atol=0)
        audits=dict(label=inspect(net,examples,held),ordinary=inspect(net,anchors,held_anchor),
                    phase3=inspect(net,examples,held & (x['phase']==3)))
        row=brief(evaluate(p,path,DEV),base)
        doc['curve'].append(dict(step=step,training_s=elapsed,dev=row,audit=audits,sha256=sha(path)))
        print(name,step,round(row['mean'],3),round(row['delta'],3),np.round(row['ci'],2),
              'held-change',audits['ordinary']['changed'],'phase3-learned',audits['phase3']['recovered'],flush=True)
        if row['wrong']==0 and row['mean']>best:
            best=row['mean']
            shutil.copyfile(path,dest/'best.pt')
            doc.update(best_step=step,best_sha=sha(path))
        write(file,doc)
        if step>=192 and max(r['dev']['delta'] for r in doc['curve'])<-4 and row['delta']<-8:break
        start=time.monotonic()
    doc['complete']=True
    write(file,doc)


def choose(p):
    lock=OUT/'selection.json'
    if lock.exists():
        assert sha(OUT/'candidate.pt')==read(lock)['sha256']
        return
    base=evaluate(p,MODEL,SELECT)
    result={}
    for name in ARMS:
        path=OUT/name/'best.pt'
        meta=read(OUT/name/'curve.json')
        assert meta['complete'] and meta['best_sha']==sha(path)
        stats=brief(evaluate(p,path,SELECT),base)
        result[name]=dict(**stats,step=meta['best_step'],sha256=sha(path))
        print('selection',name,stats['mean'],stats['delta'],stats['ci'],flush=True)
    winner=max((k for k in ARMS if not result[k]['wrong']),key=lambda k:result[k]['mean'])
    shutil.copyfile(OUT/winner/'best.pt',OUT/'candidate.pt')
    freeze(lock,dict(winner=winner,parent=sha(MODEL),sha256=sha(OUT/'candidate.pt'),
                     base=brief(base),comparison=result))
    print('locked',winner,flush=True)


if __name__=='__main__':
    protocol()
    p=pool()
    try:
        base=evaluate(p,MODEL,DEV)
        for name in ARMS:fit(p,name,base)
        choose(p)
    finally:p.close()
