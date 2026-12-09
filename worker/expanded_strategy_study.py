"""Extend whole-network PPO in the expanded action space and select a frozen MC parent."""
import argparse
import shutil
import time

import numpy as np
import torch

from fresh_trim_train import RUN as FRESH, REF, Pool, saved, checkpoint, evaluate, digest
from offline_eval import freeze
from search_core import publish
from search_report import read, pair, stats
from train_tokens import learn, make_agent


RUN = FRESH.parent/'expanded-strategy'
BASE = FRESH/'best.pt'
GUIDED = FRESH.parent/'trajectory-guided-student/ordinary/best.pt'
DEV, SELECT, TEST = 81000000, 81100000, 81200000
ARMS = {
    'low-rate': (BASE, 80000000, 83811, .000018, .85, 0., 96),
    'anchored': (BASE, 80100000, 83573, .000035, .90, .12, 96),
    'scratch-continuation': (FRESH/'scratch-long/best.pt', 80200000, 82989, .000075, .88, 0., 160),
}


def file_save(obj, path):
    tmp = path.with_suffix('.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def scores(pool, path, seed, n):
    cache = RUN/'scores'/f'{digest(path)}-{seed}-{n}.json'
    if not cache.exists():
        rows = evaluate(saved(path),pool,seed,n)
        publish(cache, rows)
    rows = read(cache)
    assert [r['seed'] for r in rows] == list(range(seed, seed+n))
    return rows


def mean(rows):
    return float(np.mean([r['score'] for r in rows]))


def mix_weights(target, sources, coefficients, step):
    weights = [torch.load(p, map_location='cpu')['state'] for p in sources]
    state = {k:sum(w[k]*c for w,c in zip(weights, coefficients))/sum(coefficients) for k in weights[0]}
    file_save(dict(arch='fresh-trim', state=state, forecast=False, stage='PPO weight average', step=step), target)


def train_arm(pool, name, settings=None, dev_seed=DEV):
    path, seed, draw, rate, temp, kl, minimum = ARMS[name] if settings is None else settings
    folder = RUN/name
    folder.mkdir(parents=True, exist_ok=True)
    log_file, resume = folder/'progress.json', folder/'resume.pt'
    if log_file.exists() and read(log_file).get('complete'):
        return
    torch.manual_seed(draw)
    rng = np.random.default_rng(draw)
    net, guide = saved(path), saved(path) if kl else None
    assert sum(p.numel() for p in net.parameters() if p.requires_grad) == 98146
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=.0001)
    agent = make_agent(net,'cuda','sample',None,torch,temperature=temp)
    log = dict(source=digest(path),seed=seed,draw=draw,rate=rate,temperature=temp,kl=kl,
               curve=[],validation=[],complete=False,minimum=minimum,max_updates=512)
    if resume.exists():
        snap = torch.load(resume,map_location='cpu',weights_only=False)
        log = snap['log']
        assert log['source'] == digest(path)
        if log.get('complete'):
            publish(log_file,log)
            return
        net.load_state_dict(snap['net'])
        opt.load_state_dict(snap['opt'])
        rng.bit_generator.state = snap['numpy']
        torch.cuda.set_rng_state(snap['cuda'])
        torch.set_rng_state(snap['torch'])
    dev_base = scores(pool,path,dev_seed,384)
    if not log['validation']:
        log['validation'].append(dict(step=0,mean=mean(dev_base),average_mean=mean(dev_base)))
        log['high'] = mean(dev_base)
        log['last_gain'] = 0
        shutil.copy2(path,folder/'best.pt')
    for step in range(len(log['curve'])+1,513):
        start = time.monotonic()
        first = seed + (step-1)*pool.n
        metrics, frames = pool.run(range(first,first+pool.n),False,agent,True)
        decisions, loss = learn(net,opt,frames,rng,None,'cuda',torch,False,temperature=temp,
                                policy_reference=guide,reference_weight=kl)
        del frames
        log['curve'].append(dict(step=step,games=pool.n,decisions=decisions,mean=float(metrics[:,0].mean()),
                                 seconds=time.monotonic()-start,actor_loss=loss[0],value_loss=loss[1]))
        if step not in (4,8) and step%16:
            continue
        current = folder/f'update-{step:03}.pt'
        checkpoint(net,current,'full PPO',step)
        points = mean(scores(pool,current,dev_seed,384))
        previous = sorted(folder.glob('update-*.pt'))[-4:]
        average = folder/f'mean-{step:03}.pt'
        mix_weights(average,[path]+previous,[1]+[1]*len(previous),step)
        avg_points = mean(scores(pool,average,dev_seed,384))
        best = max(points,avg_points)
        if best > max(max(v['mean'],v['average_mean']) for v in log['validation']):
            shutil.copy2(current if points>avg_points else average,folder/'best.pt')
        if best >= log['high']+2:
            log['high'],log['last_gain'] = best,step
        log['validation'].append(dict(step=step,mean=points,average_mean=avg_points))
        if step>=minimum and step-log['last_gain']>=96:
            log['stop'] = '96 updates without two more development points (including averaged weights)'
        if step==512:
            log['stop'] = '512-update budget'
        log['complete'] = 'stop' in log
        file_save(dict(log=log,net=net.state_dict(),opt=opt.state_dict(),numpy=rng.bit_generator.state,
                       cuda=torch.cuda.get_rng_state(),torch=torch.get_rng_state()),resume)
        publish(log_file,log)
        print(name,step,round(points,2),round(avg_points,2),flush=True)
        if log['complete']:
            break


def phase_one(pool):
    folder = RUN/'ppo'
    folder.mkdir(parents=True,exist_ok=True)
    protocol()
    final = folder/'result.json'
    if final.exists():
        assert read(final)['winner']==digest(folder/'best.pt')
        return
    assert digest(BASE)==read(FRESH/'selection.json')['winner']['sha256']
    for name in ARMS:
        train_arm(pool,name)
    blend = folder/'cross-seed.pt'
    mix_weights(blend,[BASE,RUN/'low-rate/best.pt',RUN/'anchored/best.pt'],[1,1,1],0)
    choices = dict(previous=BASE,**{k:RUN/k/'best.pt' for k in ARMS},combined=blend)
    select_rows = {k:scores(pool,p,SELECT,2048) for k,p in choices.items()}
    winner = max(select_rows,key=lambda k:mean(select_rows[k]))
    shutil.copy2(choices[winner],folder/'best.pt')
    report = dict(name=winner,winner=digest(folder/'best.pt'),previous=digest(BASE),
                  selection={k:dict(mean=mean(v),vs_previous=pair(v,select_rows['previous'])) for k,v in select_rows.items()})
    publish(folder/'selection.json',report)
    tests = {k:scores(pool,p,TEST,4096) for k,p in
             dict(winner=folder/'best.pt',previous=BASE,trajectory=REF,guided=GUIDED).items()}
    report['test'] = {k:dict(stats=stats(v),vs_winner=pair(v,tests['winner'])) for k,v in tests.items()}
    report['training_games'] = {k:sum(x['games'] for x in read(RUN/k/'progress.json')['curve']) for k in ARMS}
    publish(final,report)
    print('PPO fixed',winner,{k:round(mean(v),2) for k,v in tests.items()},flush=True)


def protocol():
    (RUN/'ppo').mkdir(parents=True,exist_ok=True)
    freeze(RUN/'ppo/protocol.json',dict(arms={name:dict(parent=digest(path),train=seed,
           initialization_rng=draw,lr=rate,temperature=temp,reference_kl=kl,min_updates=minimum)
           for name,(path,seed,draw,rate,temp,kl,minimum) in ARMS.items()},
           dev=[DEV,384],selection=[SELECT,2048],test=[TEST,4096],games_per_update=128,
           patience_updates=96,minimum_material_gain=2,max_updates=512,
           average='starting weights and the four most recent saved checkpoints, equal weights',
           final_mixture='starting weights and both warm-start arm champions, equal weights'))


def finalize_averages(pool):
    """Select additional averaging windows before any Monte Carlo games are collected."""
    primary=RUN/'ppo/best.pt'
    assert digest(primary)==read(RUN/'ppo/result.json')['winner']
    folder=RUN/'ppo-final'
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        assert read(folder/'result.json')['winner']==digest(folder/'best.pt')
        return
    screen,select,test=81300000,81400000,81500000
    freeze(folder/'protocol.json',dict(screen=[screen,512],select=[select,3072],test=[test,4096],
           selection='Three highest screen means plus original PPO screen winner and starting incumbent',
           mixtures='Top four raw checkpoints per arm, same-origin cross-arm averages and 25/75% interpolation',
           polish='If the first selection gain is at least 2 and a competitive arm peaks within its final '
                  '32 updates, run a lower-rate continuation on a new training and development seed range'))
    choices={'ppo-screen':primary,'original':BASE}
    stage=read(RUN/'ppo/result.json')
    selected_delta=stage['selection'][stage['name']]['vs_previous']['delta']
    late_peak=False
    for arm in ARMS:
        history=read(RUN/arm/'progress.json')['validation']
        peak=max(history,key=lambda r:max(r['mean'],r['average_mean']))
        if stage['selection'][arm]['vs_previous']['delta']>=selected_delta-5 and peak['step']>=history[-1]['step']-32:
            late_peak=True
    if selected_delta>=2 and late_peak:
        train_arm(pool,'polish',(primary,80300000,83447,.000010,.8,.16,96),dev_seed=81600000)
        choices['polish']=RUN/'polish/best.pt'
    def add(name,inputs,coefficients):
        dest=folder/(name+'.pt')
        mix_weights(dest,inputs,coefficients,0)
        choices[name]=dest
    for arm,settings in ARMS.items():
        log=read(RUN/arm/'progress.json')
        top=sorted(log['validation'][1:],key=lambda r:-r['mean'])[:4]
        inputs=[RUN/arm/f"update-{r['step']:03}.pt" for r in top]
        add(arm+'-top',inputs,[1]*len(inputs))
        add(arm+'-top-with-start',[settings[0],*inputs],[2]+[1]*len(inputs))
    add('warm-top-across',[choices['low-rate-top'],choices['anchored-top']],[1,1])
    add('warm-top-across-with-start',[BASE,choices['warm-top-across']],[1,2])
    origin=ARMS['scratch-continuation'][0] if read(RUN/'ppo/result.json')['name']=='scratch-continuation' else BASE
    add('quarter-update',[origin,primary],[3,1])
    add('three-quarter-update',[origin,primary],[1,3])
    screening={k:scores(pool,p,screen,512) for k,p in choices.items()}
    finalists={'ppo-screen':primary,'original':BASE}
    for name in sorted(choices,key=lambda k:-mean(screening[k]))[:3]:
        finalists[name]=choices[name]
    selection={k:scores(pool,p,select,3072) for k,p in finalists.items()}
    best=max(finalists,key=lambda k:mean(selection[k]))
    shutil.copy2(finalists[best],folder/'best.pt')
    report=dict(name=best,winner=digest(folder/'best.pt'),screen={k:mean(v) for k,v in screening.items()},
                select={k:dict(mean=mean(v),vs_original=pair(v,selection['original'])) for k,v in selection.items()})
    publish(folder/'selection.json',report)
    tests={k:scores(pool,p,test,4096) for k,p in
           dict(winner=folder/'best.pt',previous=BASE,trajectory=REF,guided=GUIDED).items()}
    report['test']={k:dict(stats=stats(v),vs_winner=pair(v,tests['winner'])) for k,v in tests.items()}
    publish(folder/'result.json',report)
    print('Averaging fixed',best,{k:round(mean(v),2) for k,v in tests.items()},flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.parse_args()
    torch.set_num_threads(1)
    pool=Pool(128,6,trim_decisions=True,preserve_parent=True)
    try:
        phase_one(pool)
    finally:
        pool.close()
