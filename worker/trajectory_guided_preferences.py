"""Distill terminal action preferences on inventory states where the two policies differ."""
import json
import numpy as np
import torch
from torch.nn import functional as F

from averaged_mc_data import ROOT as ARCHIVE
from fresh_trim_train import Pool, saved, evaluate, checkpoint
from search_report import pair, stats
from search_core import digest, publish
from trajectory_guided_eval import OUT, BENCHMARK


def read(path):
    return json.loads(path.read_text())


def search_evidence(data):
    scores = data['returns']
    selected = scores[:, :, :6].mean(axis=2).argmax(axis=1)
    test = scores[:, :, 6:].mean(axis=2)
    gains = test[np.arange(len(test)), selected] - test[:, 0]
    proposals = np.take_along_axis(data['ids'], data['options'], axis=1)[:, :2]
    a,b = proposals.T
    serve = (a < 28) & (b < 28)
    groups = {'all':np.ones(len(a), bool),
              'same_ingredient_different_plate':serve & (a//4 == b//4),
              'different_ingredient':serve & (a//4 != b//4),
              'prep_or_wait':~serve}
    from search_report import interval
    return {key:dict(roots=int(mask.sum()), mean=float(gains[mask].mean()), ci=interval(gains[mask]))
            for key,mask in groups.items() if mask.any()}


def training_data(directory, parent):
    keys = ('state', 'x', 'ids', 'options', 'returns')
    chunks = {key: [] for key in keys}
    for shard in range(8):
        path = directory/f'part-{shard:02}.npz'
        info = read(path.with_suffix('.json'))
        assert info['candidate'] == digest(parent) and info['data_sha256'] == digest(path)
        with np.load(path) as arrays:
            np.testing.assert_array_equal(arrays['seed'], np.arange(75900000+128*shard, 75900000+128*(shard+1)))
            for key in keys:
                chunks[key].append(arrays[key])
    data = {k: np.concatenate(v) for k,v in chunks.items()}
    scores = data['returns']
    winner = scores.mean(axis=2).argmax(axis=1)
    index = np.arange(len(winner))
    differences = scores[index, winner, None, :] - scores
    # Use both independent halves. A noisy win or a tie yields no preference label.
    advantage = differences.mean(2) - differences.std(2, ddof=1)/np.sqrt(scores.shape[2])
    weight = np.clip((advantage-3)/40, 0, 1)
    weight *= (differences[:, :, :6].mean(2) > 0) & (differences[:, :, 6:].mean(2) > 0)
    # Changing a decision requires a credible comparison against the actual incumbent.
    weight[(winner != 0) & (weight[:, 0] == 0)] = 0
    usable = np.flatnonzero(weight.sum(1) > 0)
    data.update(winner=winner, weight=weight)
    tensors = {k:torch.as_tensor(v, device='cuda') for k,v in data.items() if k!='returns'}
    return tensors, usable[winner[usable] == 0], usable[winner[usable] != 0], search_evidence(data)


def general_states():
    # Match the current student's action distribution away from the new comparisons.
    chunks = {k:[] for k in ('state','x','ids')}
    for index in range(8):
        path = ARCHIVE/f'search/part-{index:03}.npz'
        assert read(path.with_suffix('.json'))['sha256'] == digest(path)
        with np.load(path) as data:
            chosen = np.flatnonzero(data['anchor_seed'] % 13 != 0)[::2]
            for key in chunks:
                chunks[key].append(data['anchor_'+key][chosen])
    return tuple(torch.as_tensor(np.concatenate(parts),device='cuda') for parts in chunks.values())


@torch.inference_mode()
def audit(directory):
    record = read(directory/'result.json')
    parent = OUT/'ordinary/best.pt'
    candidate = directory/'candidate.pt'
    assert record['parent'] == digest(parent) and record['candidate'] == digest(candidate)
    networks = [saved(path) for path in (parent,candidate)]
    source = OUT/'ordinary/third-proposal.npz'
    assert read(source.with_suffix('.json'))['data_sha256'] == digest(source)
    with np.load(source) as data:
        state = torch.from_numpy(data['state']).cuda()
        # Store features with the same precision used in the training buffers.
        x = torch.from_numpy(data['x']).cuda().float()
        ids = torch.from_numpy(data['ids']).cuda()
        picks = [net(state,x,ids)[0].argmax(1).cpu().numpy() for net in networks]
        options, scores = data['options'], data['returns'].astype(float).mean(2)
    covered = (options == picks[1][:,None]).any(1)
    for_student = picks[1] == options[:,0]
    ix = np.flatnonzero(covered)
    difference = scores[ix,(options[ix] == picks[1][ix,None]).argmax(1)] - scores[ix,0]
    # Also measure changes on archived held-out states where neither model guided the label.
    blocks = {key:[] for key in ('state','x','ids')}
    for shard in range(32):
        with np.load(ARCHIVE/f'search/part-{shard:03}.npz') as arrays:
            mask = arrays['seed'] % 13 == 0
            for key in blocks:
                blocks[key].append(arrays[key][mask])
    state,x,ids = [torch.as_tensor(np.concatenate(v),device='cuda') for v in blocks.values()]
    teacher = saved(BENCHMARK)
    decisions = []
    for net in [*networks, teacher]:
        decisions.append(torch.cat([net(s,r.float(),a)[0].argmax(1) for s,r,a in
                                    zip(state.split(256),x.split(256),ids.split(256))]).cpu().numpy())
    before,after,ref = decisions
    board = state[:,0,6].cpu().numpy() != 0
    masks = {'inventory_disagreement':~board & (before != ref),
             'inventory_agreement':~board & (before == ref),'board':board}
    publish(directory/'decision-audit.json', dict(parent=record['parent'],candidate=record['candidate'],
            pilot=dict(roots=len(picks[0]), feature_rounding_changes=int((picks[0] != options[:,0]).sum()),
                       still_incumbent=int(for_student.sum()),outside_options=int((~covered).sum()),
                       covered_changes=int((covered & ~for_student).sum()),
                       mean_measured_gain_when_covered=float(difference.mean())),
            archived={k:dict(roots=int(m.sum()),changed=int(((before!=after)&m).sum()))
                      for k,m in masks.items()}))


def main():
    torch.set_num_threads(1)
    torch.manual_seed(759)
    rng = np.random.default_rng(759)
    directory = OUT/'preferences'
    if (directory/'result.json').exists():
        raise FileExistsError(directory/'result.json')
    parent = OUT/'ordinary/best.pt'
    assert digest(parent) == read(OUT/'ordinary/result.json')['selected_sha256']
    data, keep, change, evidence = training_data(directory, parent)
    anchors = general_states()
    student, original, reference = saved(parent), saved(parent), saved(BENCHMARK)
    assert sum(p.numel() for p in student.parameters()) == 98146
    with torch.no_grad():
        targets = []
        for s,x,a in zip(*(v.split(256) for v in anchors)):
            targets.append(original(s,x.float(),a)[0].softmax(1))
        targets = torch.cat(targets)
    optimizer = torch.optim.AdamW(student.parameters(), lr=.000025, weight_decay=.0001)
    pool = Pool(128,6,trim_decisions=True,preserve_parent=True)
    dev, test = 76000000, 76100000
    report = dict(parent=digest(parent), teacher=digest(BENCHMARK), parameters=98146, games=1024,
                  branches=1024*3*12, keep_roots=len(keep), change_roots=len(change),
                  dev=[dev,1024], test=[test,4096], search=evidence, development=[])
    try:
        baseline = evaluate(original,pool,dev,1024)
        best = -np.inf
        for step in range(1,257):
            ix = np.r_[rng.choice(change,48), rng.choice(keep,48)]
            s,x,a = (data[k][ix] for k in ('state','x','ids'))
            logits = student(s, x.float(), a)[0]
            options = logits.gather(1, data['options'][ix].long())
            picked = options.gather(1, data['winner'][ix,None])
            weight = data['weight'][ix]
            ranking = (weight * F.softplus(.7 - (picked-options))).sum()/weight.sum()
            general = rng.integers(len(targets), size=160)
            s,x,a = (v[general] for v in anchors)
            full = student(s,x.float(),a)[0]
            loss = ranking + 3*F.kl_div(full.log_softmax(1), targets[general], reduction='batchmean')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), .8)
            optimizer.step()
            if step in (16,64,128,256):
                rows = evaluate(student,pool,dev,1024)
                measured = pair(rows,baseline)
                report['development'].append(dict(step=step, mean=stats(rows)['mean'], vs_parent=measured))
                if measured['delta'] > best:
                    best = measured['delta']
                    report['best_step'] = step
                    checkpoint(student,directory/'candidate.pt','disagreement preferences',step)
                publish(directory/'progress.json',report)
                print(step, measured,flush=True)
        networks = dict(candidate=saved(directory/'candidate.pt'),parent=original,trajectory=reference)
        runs = {key:evaluate(net,pool,test,4096) for key,net in networks.items()}
        report.update(candidate=digest(directory/'candidate.pt'),
                      models={key:stats(v) for key,v in runs.items()},
                      scores={key:[int(r['score']) for r in v] for key,v in runs.items()},
                      paired={key:pair(runs['candidate'],runs[key]) for key in ('parent','trajectory')})
        publish(directory/'result.json', report)
        print(report['paired'],flush=True)
    finally:
        pool.close()


if __name__ == '__main__':
    import argparse
    cli = argparse.ArgumentParser()
    cli.add_argument('--audit',action='store_true')
    if cli.parse_args().audit:
        audit(OUT/'preferences')
    else:
        main()
