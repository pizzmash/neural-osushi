"""Warm-start all trajectory weights, train on official score and evaluate on disjoint seeds."""
import argparse
import hashlib
import json
import time

from token_rollout import BASE, Pool
from planning_env import OUT
import numpy as np
from train_tokens import learn, make_agent, write
from search_report import pair, stats

RUN = OUT/'full-trim-ppo'
PARENT = OUT/'offline-policy-v2/trajectory/best.pt'
PREVIOUS = OUT/'trim-v1/calibrated/best.pt'
PARENT_HASH = 'd9957541b5a81057b3b8edb090a7c3a54fc4e99f575b07ea8a903bbe9bf651a3'
TRAIN, DEV, SELECT, TEST = 48200000, 48300000, 48400000, 48500000


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def baseline(device='cuda'):
    import torch
    from trim_policy import FullTrimPolicy
    if digest(PARENT)!=PARENT_HASH:
        raise ValueError('Trajectory checkpoint differs from the fixed reference')
    ck=torch.load(PARENT,map_location='cpu')
    net=FullTrimPolicy(np.loadtxt(BASE,delimiter=','))
    missing,extra=net.load_state_dict(ck['state'],strict=False)
    assert set(missing)=={'first_cut.weight','first_cut.bias'} and not extra
    # These input columns were zero everywhere in trajectory's observation contract.
    with torch.no_grad():
        net.token.weight[:,38:40].zero_()
    return net.to(device)


def load(path):
    import torch
    from trim_policy import TrimPolicy
    ck=torch.load(path,map_location='cpu')
    if ck['arch']=='trim-trajectory':
        net=TrimPolicy(np.loadtxt(BASE,delimiter=','),ck['margin'],ck['cut_context'])
        net.fresh_margin=ck['fresh_margin']
        net.reentry_margin=ck['reentry_margin']
    else:
        assert ck['arch']=='full-trim-ppo'
        net=baseline()
    net.load_state_dict(ck['state'])
    return net.cuda().eval()


def checkpoint(net,path,step):
    import torch
    temp=path.with_suffix('.tmp')
    torch.save(dict(arch='full-trim-ppo',forecast=False,state=net.state_dict(),
                    update=step,parent_sha256=PARENT_HASH),temp)
    temp.replace(path)


def evaluate(net,pool,seed,count):
    import torch
    if count%pool.n:
        raise ValueError('Use a multiple of the parallel environment count')
    agent=make_agent(net,'cuda','greedy',None,torch)
    rows=[]
    for at in range(seed,seed+count,pool.n):
        metrics,_=pool.run(range(at,at+pool.n),False,agent)
        for i,m in enumerate(metrics):
            rows.append(dict(seed=at+i,**dict(zip(pool.metrics,m.tolist()))))
    return rows


def train(pool,args):
    import torch
    if (RUN/'curve.json').exists():
        raise FileExistsError(RUN/'curve.json')
    torch.manual_seed(14827)
    rng=np.random.default_rng(14827)
    net=baseline()
    initial={name:p.detach().clone() for name,p in net.named_parameters()}
    assert all(p.requires_grad for p in net.parameters())
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,weight_decay=.0001)
    sample=make_agent(net,'cuda','sample',None,torch,temperature=args.temperature)
    reference=evaluate(net,pool,DEV,args.dev_count)
    start=time.monotonic()
    log=dict(parent_sha256=PARENT_HASH,batch=pool.n,workers=args.workers,lr=args.lr,
             train_seed=TRAIN,dev_seed=DEV,trainable=sum(p.numel() for p in net.parameters()),
             device=torch.cuda.get_device_name(),temperature=args.temperature,
             dev_reference=stats(reference),curve=[],dev=[])
    for step in range(1,args.updates+1):
        at=time.monotonic()
        seeds=range(TRAIN+(step-1)*pool.n,TRAIN+step*pool.n)
        rows,frames=pool.run(seeds,False,sample,True)
        collected=time.monotonic()
        count,loss=learn(net,optimizer,frames,rng,None,'cuda',torch,False,temperature=args.temperature)
        del frames
        rollout,update=collected-at,time.monotonic()-collected
        log['curve'].append(dict(update=step,episodes=len(rows),decisions=count,
            sampled_mean=float(rows[:,0].mean()),fresh_returns=int(rows[:,-3].sum()),
            rollout_s=rollout,update_s=update,actor_loss=loss[0],critic_loss=loss[1]))
        if step in (1,4,8,16,24,32,48,64,80,96) or step==args.updates:
            dev=evaluate(net,pool,DEV,args.dev_count)
            result=pair(dev,reference)
            log['dev'].append(dict(update=step,mean=stats(dev)['mean'],paired=result))
            checkpoint(net,RUN/f'update-{step}.pt',step)
            print(step,'episodes',step*pool.n,'sample',round(rows[:,0].mean(),1),'dev delta',
                  round(result['delta'],2),'CI',result['ci'],flush=True)
        log['elapsed_s']=time.monotonic()-start
        write(RUN/'curve.json',log)
        if step>=32 and step%16==0 and all(x['paired']['delta']<0 for x in log['dev'][-3:]):
            break
    changes={}
    for name,p in net.named_parameters():
        group=name.split('.')[0]
        changes[group]=changes.get(group,0.)+float((p.detach()-initial[name]).square().sum())
    log['weight_change_l2']={k:v**.5 for k,v in changes.items()}
    log['complete']=True
    write(RUN/'curve.json',log)


def qualify(pool):
    import shutil
    log=json.loads((RUN/'curve.json').read_text())
    if not log.get('complete'):
        raise ValueError('Training incomplete')
    shortlist=sorted(log['dev'],key=lambda s:s['mean'],reverse=True)[:3]
    base=evaluate(baseline(),pool,SELECT,1024)
    selection=[]
    for item in shortlist:
        path=RUN/f"update-{item['update']}.pt"
        rows=evaluate(load(path),pool,SELECT,1024)
        selection.append(dict(update=item['update'],sha256=digest(path),paired=pair(rows,base)))
    winner=max(selection,key=lambda s:s['paired']['delta'])
    shutil.copyfile(RUN/f"update-{winner['update']}.pt",RUN/'best.pt')
    write(RUN/'selection.json',dict(seed=SELECT,count=1024,candidates=selection,winner=winner))
    print('Selected',winner,flush=True)
    reports={}
    trials={}
    for name,net in [('ppo',load(RUN/'best.pt')),('trajectory',baseline()),('adapter',load(PREVIOUS))]:
        rows=evaluate(net,pool,TEST,2048)
        write(RUN/f'test-{name}.json',rows)
        trials[name]=rows
        reports[name]=dict(**stats(rows),**{k:sum(r[k] for r in rows) for k in
                ('fresh_returns','reentry_returns','wrong')},
                avg_wait_s=np.mean([r['wait_s'] for r in rows]),
                avg_prep=np.mean([r['prep'] for r in rows]),
                avg_bonus_points=np.mean([r['bonus_points'] for r in rows]))
        print(name,reports[name]['mean'],flush=True)
    write(RUN/'result.json',dict(seed=TEST,count=2048,models=reports,sha256=digest(RUN/'best.pt'),
         paired={k:pair(trials['ppo'],trials[k]) for k in ('trajectory','adapter')}))


def finalists(pool):
    paths={'standard':RUN,'tempered':RUN/'tempered'}
    screens={name:json.loads((path/'selection.json').read_text()) for name,path in paths.items()}
    assert all(s['seed']==SELECT and s['count']==1024 for s in screens.values())
    winner=max(paths,key=lambda name:screens[name]['winner']['paired']['delta'])
    path=paths[winner]/'best.pt'
    if digest(path)!=screens[winner]['winner']['sha256']:
        raise ValueError('Selection hash mismatch')
    write(RUN/'release.json',dict(protocol=winner,model=path.relative_to(RUN).as_posix(),
                                 sha256=digest(path),selection_seed=SELECT))
    seed=48700000
    rows={name:json.loads((paths['tempered']/f'test-{source}.json').read_text())
          for name,source in [('tempered','ppo'),('trajectory','trajectory'),('adapter','adapter')]}
    rows['standard']=evaluate(load(paths['standard']/'best.pt'),pool,seed,2048)
    write(RUN/'standard-common-test.json',rows['standard'])
    if any([r['seed'] for r in data]!=list(range(seed,seed+2048)) for data in rows.values()):
        raise ValueError('Mismatched final seeds')
    names=('delivered','prep','bonus_points','wait_s','continue_cuts','fresh_returns','reentry_returns')
    summary={k:dict(**stats(data),wrong=int(sum(r['wrong'] for r in data)),
                    behavior={n:float(np.mean([r[n] for r in data])) for n in names})
             for k,data in rows.items()}
    write(RUN/'common-test.json',dict(selected=winner,seed=seed,count=2048,models=summary,
         paired={k:pair(rows[winner],data) for k,data in rows.items() if k!=winner}))
    print(winner,'common test',summary[winner],flush=True)


def report():
    import torch
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from pathlib import Path
    curve=json.loads((RUN/'curve.json').read_text())
    selection=json.loads((RUN/'selection.json').read_text())
    step=selection['winner']['update']
    if digest(RUN/'best.pt')!=selection['winner']['sha256']:
        raise ValueError('Selected checkpoint changed')
    ref=baseline('cpu').state_dict()
    weights=torch.load(RUN/'best.pt',map_location='cpu')['state']
    # A fresh torch initialization only affects the first head, which is
    # explicitly initialized to constants. Every shared tensor comes from trajectory.
    movement={}
    for name,value in weights.items():
        group=name.split('.')[0]
        movement[group]=movement.get(group,0.)+float((ref[name]-value).square().sum())
    records=curve['curve']
    compute=sum(r['update_s']+r['rollout_s'] for r in records)
    total=sum(r['episodes'] for r in records)
    summary=dict(episodes=total,decisions=sum(r['decisions'] for r in records),selected_update=step,
                 compute_seconds=compute,games_per_second=total/compute,elapsed_s=curve['elapsed_s'],
                 selected_change_l2={k:v**.5 for k,v in movement.items()})
    root=OUT/'full-trim-ppo'
    native=root/'native-compare.json'
    release=root/'release.json'
    if native.exists() and release.exists() and json.loads(release.read_text())['sha256']==digest(RUN/'best.pt'):
        raw=json.loads(native.read_text())
        models={'ppo':f"../{RUN.relative_to(OUT).as_posix()}/best.pt",'trajectory':'../offline-policy-v2/trajectory/best.pt'}
        by_model={k:sorted((r for r in raw if r['model']==name),key=lambda r:r['seed']) for k,name in models.items()}
        seeds={k:[r['seed'] for r in rows] for k,rows in by_model.items()}
        if seeds['ppo']!=seeds['trajectory'] or len(set(seeds['ppo']))!=len(seeds['ppo']):
            raise ValueError('Native pairs incomplete')
        summary['native']={k:dict(**stats(rows),wrong=sum(r['incorrect'] for r in rows))
                           for k,rows in by_model.items()}
        summary['native']['paired']=pair(by_model['ppo'],by_model['trajectory'])
    write(RUN/'summary.json',summary)
    font=Path('/mnt/c/Windows/Fonts/meiryo.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
    batch=curve['batch']
    fig,(left,right)=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    left.plot([r['update']*batch for r in records],[r['sampled_mean'] for r in records],
              color='#2574a9',lw=1.6)
    left.set_title('行動を確率的に選ぶ学習試合');left.set_ylabel(f'{batch}試合ごとの平均得点')
    dev=curve['dev']
    x=[0]+[r['update']*batch for r in dev]
    delta=[0]+[r['paired']['delta'] for r in dev]
    ci=np.array([[0.,0.]]+[r['paired']['ci'] for r in dev])
    right.fill_between(x,ci[:,0],ci[:,1],color='#287853',alpha=.15,label='対応のある95%信頼区間')
    right.axhline(0,color='0.45',ls='--',lw=.8)
    right.plot(x,delta,'o-',color='#287853',ms=4)
    right.axvline(step*batch,color='0.45',ls=':',label='別のシードで選定した重み')
    right.set_title(f"開発用{curve['dev_reference']['n']}シードでの自律プレイ")
    right.set_ylabel('初期方策との平均点差');right.legend(frameon=False,fontsize=8)
    for ax in (left,right):
        ax.set_xlabel('累積学習試合数');ax.grid(axis='y',alpha=.2)
        ax.spines[['top','right']].set_visible(False)
    fig.savefig(RUN/'learning.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('train','qualify','all','report','finalists'))
    parser.add_argument('--updates',type=int)
    parser.add_argument('--batch',type=int,default=128)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--lr',type=float)
    parser.add_argument('--tempered',action='store_true',help='Second protocol with low-temperature collection')
    args=parser.parse_args()
    args.temperature,args.dev_count=1.,256
    if args.tempered:
        RUN=RUN/'tempered'
        TRAIN, TEST = 48600000,48700000
        args.temperature,args.dev_count=.55,768
    if args.updates is None:
        args.updates=40 if args.tempered else 64
    if args.lr is None:
        args.lr=.000006 if args.tempered else .000025
    if args.batch<=0 or 256%args.batch or args.updates<=0 or args.workers<=0:
        parser.error('Batch must divide 256. Counts must be positive.')
    RUN.mkdir(parents=True,exist_ok=True)
    if args.mode=='report':
        report()
        raise SystemExit(0)
    pool=Pool(args.batch,args.workers,trim_decisions=True)
    try:
        import torch
        torch.set_num_threads(1)
        if args.mode in ('train','all'):
            train(pool,args)
        if args.mode in ('qualify','all'):
            qualify(pool)
        if args.mode=='finalists':
            if args.tempered:
                raise ValueError('Compare the two protocols from the main experiment directory')
            finalists(pool)
    finally:
        pool.close()
