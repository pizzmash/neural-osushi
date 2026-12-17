"""Distill selected strategic decisions on states visited by the current student."""
import argparse
import numpy as np
import torch
from torch.nn import functional as F

from averaged_mc_fit import ROOT as PREVIOUS, REF, saved, records, evaluate, Pool, digest, read
from search_core import publish
from search_report import pair, stats
from train_tokens import make_agent


ROOT = PREVIOUS.parent / 'trajectory-guided-student'
SOURCE = PREVIOUS / 'best.pt'
TRAIN, DEV, TEST = 75200000, 75300000, 75400000


@torch.no_grad()
def label(states, features, actions, source, teacher, scope, branches=None):
    tensors = [torch.as_tensor(a, device='cuda') for a in (states, features, actions)]
    proposals, controls = [], []
    for s, x, a in zip(*(v.split(256) for v in tensors)):
        proposals.append(teacher(s, x.float(), a)[0])
        controls.append(source(s, x.float(), a)[0])
    teacher_logits, original_logits = torch.cat(proposals), torch.cat(controls)
    before_first_slice = (states[:,0,7:9].sum(1)>0) & (states[:,0,38]==0)
    eligible = (states[:,0,6]==0) if scope=='inventory' else ~before_first_slice
    target = eligible.astype('f')
    teacher_action, student_action = [z.argmax(1).cpu().numpy() for z in (teacher_logits, original_logits)]
    blocked = 0
    if branches is not None:
        for i in np.flatnonzero(eligible & (teacher_action != student_action)):
            options = branches['options'][i]
            t, s = [np.flatnonzero(options == c) for c in (teacher_action[i],student_action[i])]
            if not (t.size and s.size):
                continue
            delta = branches['returns'][i,s[0]] - branches['returns'][i,t[0]]
            if delta.mean() > 4 + delta.std(ddof=1)/np.sqrt(len(delta)):
                target[i] = 0
                blocked += 1
    fraction = torch.as_tensor(target, device='cuda')[:, None]
    probs = fraction*teacher_logits.softmax(1) + (1-fraction)*original_logits.softmax(1)
    moves = np.where(target > 0, teacher_action, student_action)
    focus = eligible & (teacher_action != student_action)
    return (*tensors, probs, torch.as_tensor(moves,device='cuda'), focus, blocked)


def publish_model(model, round_id, folder, scope):
    tmp = folder/'best.tmp'
    torch.save(dict(arch='fresh-trim',state=model.state_dict(),forecast=False,
                    stage=scope+' imitation',step=round_id,parent_sha256=digest(SOURCE)),tmp)
    tmp.replace(folder/'best.pt')


def main(scope):
    folder = ROOT if scope=='inventory' else ROOT/scope
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').exists():
        raise FileExistsError(folder/'result.json')
    assert digest(SOURCE) == read(PREVIOUS/'selection.json')['sha256']
    pool = Pool(128,6,trim_decisions=True,preserve_parent=True)
    torch.set_num_threads(1)
    try:
        torch.manual_seed(752)
        rng = np.random.default_rng(752)
        source, student, teacher = saved(SOURCE), saved(SOURCE), saved(REF)
        assert sum(p.numel() for p in student.parameters()) == 98146
        data = records(32,32,all_terminal=True)
        train = data['seed'] % 13 != 0
        samples = [label(data['state'][train],data['x'][train],data['ids'][train],source,teacher,scope,
                         {k:data[k][train] for k in ('options','returns')})]
        del data
        optimizer = torch.optim.AdamW(student.parameters(),lr=.00008,weight_decay=.0001)
        dev_ref = evaluate(teacher,pool,DEV,512)
        best = -np.inf
        progress = dict(scope=scope,source=digest(SOURCE),teacher=digest(REF),train=TRAIN,dev=DEV,test=TEST,
                        parameters=98146,development=[],rollout_games=0,protected_roots=samples[0][-1])
        for round_id in range(5):
            rows = evaluate(student,pool,DEV,512)
            metric = stats(rows)
            progress['development'].append(dict(round=round_id,mean=metric['mean'],vs_teacher=pair(rows,dev_ref)))
            if metric['mean'] > best:
                best = metric['mean']
                progress['best_round'] = round_id
                publish_model(student,round_id,folder,scope)
            publish(folder/'progress.json',progress)
            print('round',round_id,'dev',round(metric['mean'],2),flush=True)
            if round_id == 4:
                break
            start = TRAIN+128*round_id
            policy = make_agent(student,'cuda','greedy',None,torch)
            _, frames = pool.run(range(start,start+128),False,policy,True)
            game_data = [np.concatenate([f[k] for f in frames]) for k in ('state','x','actions')]
            del frames
            valid = np.flatnonzero(game_data[2][:,1] >= 0)
            ix = rng.choice(valid,min(8192,len(valid)),replace=False)
            samples.append(label(*(v[ix] for v in game_data),source,teacher,scope))
            progress['rollout_games'] += 128
            # Mix the scored search roots with states from the student's changing policy.
            tensors = [torch.cat([sample[k] for sample in samples]) for k in range(5)]
            focus = np.flatnonzero(np.concatenate([sample[5] for sample in samples]))
            for _ in range(256):
                ix = np.r_[rng.integers(len(tensors[0]),size=192),rng.choice(focus,64)]
                s,x,a,probs,moves = (v[ix] for v in tensors)
                logits,_ = student(s,x.float(),a)
                loss = F.kl_div(logits.log_softmax(1),probs,reduction='batchmean')
                loss += .08*F.cross_entropy(logits,moves)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(),.8)
                optimizer.step()
        chosen = saved(folder/'best.pt')
        tested = {k:evaluate(net,pool,TEST,2048) for k,net in
                  [('source',source),('trajectory',teacher),('student',chosen)]}
        report = dict(**progress,selected_sha256=digest(folder/'best.pt'),n=2048,
                      models={k:stats(v) for k,v in tested.items()},
                      paired={k:pair(tested['student'],tested[k]) for k in ('source','trajectory')},
                      original_gap=pair(tested['source'],tested['trajectory']),
                      scores={k:[int(r['score']) for r in v] for k,v in tested.items()})
        publish(folder/'result.json',report)
        print(report['paired'],flush=True)
    finally:
        pool.close()


if __name__=='__main__':
    cli = argparse.ArgumentParser()
    cli.add_argument('--scope', choices=('inventory','ordinary'), default='inventory')
    main(cli.parse_args().scope)
