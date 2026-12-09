"""Recover changed decisions from completed plans, with separate on-policy anchors."""
from collections import Counter
import hashlib
import time
import numpy as np
import torch
from phase1_replay import read, write, sha
from phase2_search import MODEL
from phase3_search import root, futures, OUT as PH3
import phase3_search as search
from phase3_report import load
from search_core import atomic_npz
from fresh_trim_train import saved, Pool
from token_state import pack

OUT=PH3.parent/'phase4'
PH2=PH3.parent/'phase2'
ANCHOR=211200000
N_ANCHOR=1024
KEYS=('state','x','ids')


@torch.inference_mode()
def predict(net, arrays):
    return np.concatenate([net(*(torch.as_tensor(arrays[k][i:i+384],device='cuda')
                           for k in KEYS))[0].cpu().numpy() for i in range(0,len(arrays['ids']),384)])


def recover():
    d,spec,counts=load()
    assert read(PH3/'checks.json')['verified_choices']==counts['roots']
    assert spec['model']==sha(MODEL)
    candidates=read(PH3/'candidates.json')
    stable=set(candidates['stable_seeds'])
    strict={v['seed'] for v in candidates['strict']}
    records=[]
    for i in np.flatnonzero(np.isin(d['seed'],list(stable))):
        seed=int(d['seed'][i])
        p,row=root(dict(seed=seed,idx=int(d['idx'][i]),group=str(d['group'][i])))
        assert p.env.frame==d['frame'][i]
        delta=d['held'][i,2,:,0]-d['held'][i,0,:,0]
        screen=d['screen'][i,d['selected'][i,2],:,0]-d['screen'][i,0,:,0]
        strength=min(float(screen.mean()),float(delta.mean()))
        assert strength>=20
        for j,draw in enumerate(futures(row,True)):
            q=p.fork(draw)
            for depth,a in enumerate(d['trace'][i,2,j]):
                if a<0:break
                actions,features=q.env.candidates(44)
                x,ids=pack(features,actions)
                s=q.observe()
                assert int(a) in actions
                records.append((s,x,ids,seed,depth,int(a),int(seed in strict),strength,
                                str(d['group'][i]),j,int(d['held'][i,2,j,14])))
                q.env.step(int(a))
    cols=['state','x','ids','seed','depth','action','strict','strength','group','draw','changes']
    data={k:np.stack(v) for k,v in zip(cols,zip(*records))}
    data['logits']=predict(search.net.net,data)
    top=data['ids'][np.arange(len(records)),data['logits'].argmax(1)]
    changed=top!=data['action']
    by_draw=Counter(zip(data['seed'][changed],data['draw'][changed]))
    assert all(by_draw[s,j]==n for s,j,n in set(zip(data['seed'],data['draw'],data['changes'])))
    idx=np.flatnonzero(changed)
    # Each root provides one unit of mass before confidence weighting, regardless of
    # the number of repeated draws or number of interventions in the winning plan.
    unique={}
    for i in idx:
        key=tuple(data[k][i].tobytes() for k in (*KEYS,'action','seed'))
        if key not in unique:unique[key]=[int(i),0.]
        unique[key][1]+=1./int(data['changes'][i])
    ix,weight=zip(*unique.values())
    keys=(*KEYS,'seed','depth','action','strict','strength','group','logits')
    out={k:data[k][list(ix)] for k in keys}
    out['mass']=np.array(weight,dtype=np.float32)/spec['test']
    out['phase']=np.full(len(ix),3,dtype=np.int16)
    print('phase3',len(records),len(idx),len(ix),len(set(out['seed'])),flush=True)
    return out


def one_step():
    items=read(PH2/'candidates.json')['items']
    rows=[]
    for part in sorted({r['part'] for r in items}):
        path=PH2/'parts'/f'{part:03}.npz'
        assert read(path.with_suffix('.json'))['sha256']==sha(path)
        with np.load(path) as db:
            a={k:db[k] for k in (*KEYS,'logits','seed','idx')}
        for r in items:
            if r['part']!=part:continue
            j=r['row']
            assert (a['seed'][j],a['idx'][j])==(r['seed'],r['idx'])
            rows.append(dict(**{k:a[k][j] for k in (*KEYS,'logits','seed')},action=r['A']['action'],
                        strength=min(r['A']['selection'],r['A']['gain']),group=r['group'],
                        strict=0,depth=0,phase=2,mass=1.))
    return {k:np.stack([r[k] for r in rows]) for k in rows[0]}


@torch.inference_mode()
def anchors(pool,net):
    chunks=[]
    rng=np.random.default_rng(98317)
    for start in range(ANCHOR,ANCHOR+N_ANCHOR,pool.n):
        def sample(s,x,a,group):
            z=net(*(torch.as_tensor(v,device='cuda') for v in (s,x,a)))[0].cpu().numpy()
            top=z.argmax(1)
            margin=z[np.arange(len(z)),top]-np.partition(z,-2,axis=1)[:,-2]
            # Include close decisions and late play more often, without sampling by score.
            keep=(a[:,1]>=0)&(rng.random(len(a))<(.20+.34*(margin<.55)+.3*(s[:,0,0]<.17)))
            chunks.append(dict(state=s[keep],x=x[keep],ids=a[keep],logits=z[keep],seed=start+group[keep]))
            return top,None,None
        pool.run(range(start,start+pool.n),False,sample,indexed=True)
    return {k:np.concatenate([v[k] for v in chunks]) for k in chunks[0]}


def main():
    torch.set_num_threads(1)
    start=time.monotonic()
    pool=Pool(256,6,trim_decisions=True,preserve_parent=True)
    try:
        search.init()
        a=anchors(pool,search.net.net)
    finally:pool.close()
    print('anchors',len(a['ids']),flush=True)
    three=recover()
    two=one_step()
    labels={k:np.concatenate([three[k],two[k]]) for k in three}
    assert set(labels['seed']).isdisjoint(set(a['seed']))
    assert not np.any(labels['state'][:,:,18:37]) and not np.any(a['state'][:,:,18:37])
    ids=labels['ids']
    target=ids==labels['action'][:,None]
    assert (target.sum(1)==1).all()
    logits=labels['logits']
    gap=logits.max(1)-logits[target]
    assert (gap>=0).all()
    out=dict(model=sha(MODEL),groups={},anchors=len(a['ids']),anchor_seeds=[ANCHOR,N_ANCHOR])
    for phase in [2,3]:
        mask=labels['phase']==phase
        out['groups'][str(phase)]=dict(examples=int(mask.sum()),seeds=len(set(labels['seed'][mask])),
            strict=int(labels['strict'][mask].sum()),later=int((labels['depth'][mask]>0).sum()),
            reasons=dict(Counter(labels['group'][mask].tolist())),
            gaps=np.percentile(gap[mask],[0,25,50,75,90,99,100]).tolist())
    atomic_npz(OUT/'labels.npz',**labels)
    atomic_npz(OUT/'anchors.npz',**a)
    out.update(labels_sha=sha(OUT/'labels.npz'),anchors_sha=sha(OUT/'anchors.npz'),
               seconds=time.monotonic()-start)
    write(OUT/'data.json',out)
    print(out)


if __name__=='__main__':
    main()
