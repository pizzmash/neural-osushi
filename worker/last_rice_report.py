"""Aggregate paired final-score differences by opportunity, resampling whole games."""
from collections import Counter
import argparse
import multiprocessing as mp
import numpy as np

from last_rice_audit import OUT, SOURCE, Monitor, read, sha, write


def uncovered(job):
    seed, moves, indexes = job
    e = Monitor(seed)
    result = {}
    for i,a in enumerate(moves):
        if i in indexes:
            demand = e.counts()
            missing = [max(0, sum(plate[k] for plate in demand)-e.fillets.count(k)) for k in range(3)]
            # Both alternatives use ready ingredients, so neither creates a new slicing deficit.
            assert a == indexes[i]
            result[(seed,i)] = (sum(missing), sum(t is None or len(g)==3
                                                   for t,g in zip(e.orders,e.given)))
            if len(result)==len(indexes):
                break
        e.step(a)
    return result


def prep_work(rows):
    todo = {}
    for r in rows:
        todo.setdefault(r['seed'],{})[r['idx']] = r['action']
    spec = read(SOURCE/'protocol.json')
    jobs = []
    for first in sorted({s//spec['part']*spec['part'] for s in todo}):
        with np.load(SOURCE/'games'/f'{first}.npz') as f:
            moves, ptr = f['actions'].tobytes(), f['ptr']
            for seed,l,r in zip(f['seed'].tolist(),ptr,ptr[1:]):
                if seed in todo:
                    jobs.append((seed,moves[l:r],todo[seed]))
    with mp.get_context('fork').Pool(4) as pool:
        return {key:value for result in pool.map(uncovered,jobs,chunksize=32)
                for key,value in result.items()}


def interval(rows, delta):
    # Multiple missed opportunities from one game are dependent.
    _, groups = np.unique([r['seed'] for r in rows], return_inverse=True)
    counts = np.bincount(groups)
    total = np.bincount(groups, weights=delta)
    rng = np.random.default_rng(921763)
    draws = []
    for _ in range(50):
        ix = rng.integers(len(counts), size=(100,len(counts)))
        draws.extend(total[ix].sum(1)/counts[ix].sum(1))
    return np.quantile(draws, [.025,.975]).tolist()


def describe(rows):
    scores = np.asarray([r['scores'] for r in rows], dtype=float)
    delta = (scores[:,:,1]-scores[:,:,0]).mean(1)
    means = {arm:{key:float(np.mean([r[arm][key] for r in rows])) for key in rows[0][arm]}
             for arm in ('base','complete')}
    diff = {key:means['complete'][key]-value for key,value in means['base'].items()}
    assert np.isclose(delta.mean(),diff['score'])
    return dict(n=len(rows), games=len({r['seed'] for r in rows}), **means,
                delta=diff, ci95=interval(rows,delta), positive=int((delta>0).sum()),
                tied=int((delta==0).sum()), negative=int((delta<0).sum()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--late-check',action='store_true')
    args = parser.parse_args()
    dest = OUT/'late-check' if args.late_check else OUT
    run = read(dest/'run.json')
    freq = read(dest/'frequency.json')
    assert run['input_sha'] == sha(dest/'skips.json')
    rows = [r for i in range(run['parts']) for r in read(dest/'paired'/f'{i:03}.json')]
    def keys(items):
        return Counter((r['seed'],r['idx'],r['action'],tuple(r['options'])) for r in items)
    assert keys(rows) == keys(read(dest/'skips.json'))
    assert len(rows) == freq.get('late_30_subset',freq['skipped']) == run['n']
    if args.late_check:
        prev = read(OUT/'frequency.json')
        assert freq['first'] >= prev['first']+prev['games']
        assert all(r['frame']>=9000 for r in rows)
    assert all(len(r['scores'])==run['draws'] and r['alt'] in r['options']
               and not r['completed'] and r['ready'] and r['alt']%4 != r['action']%4 for r in rows)
    assert all(r['base']['reveal_lead_s']==0 for r in rows)
    assert all(r['complete']['reveal_lead_s']>0 for r in rows)
    # Categories are determined by the original state and the two proposed actions.
    groups = {'all':rows}
    work = prep_work(rows)
    for r in rows:
        a,b = (int(r[k]//4 in (3,4)) for k in ('action','alt'))
        key = ('roll' if a else 'plain') + '_to_' + ('roll' if b else 'plain')
        groups.setdefault(key,[]).append(r)
        groups.setdefault('last_sheet' if r['nori']==1 else 'other_stock',[]).append(r)
        groups.setdefault('last_30s' if r['frame']>=9000 else 'earlier',[]).append(r)
        groups.setdefault('one_option' if len(r['options'])==1 else 'several_options',[]).append(r)
        missing, pending = work[r['seed'],r['idx']]
        groups.setdefault('no_slices_needed' if missing==0 else 'slices_needed',[]).append(r)
        groups.setdefault('prep_0_2' if missing<=2 else 'prep_3_5' if missing<=5 else 'prep_6_plus',[]).append(r)
        groups.setdefault('another_order_pending' if pending else 'no_pending',[]).append(r)
    by_group = {k:describe(v) for k,v in groups.items()}
    for k,t in by_group.items():
        print(k,t['n'],*[round(t['delta'][v],3) for v in ('score','placed_s','next_serve_s','refill_cuts')],
              np.round(t['ci95'],2))
    write(dest/'result.json', dict(frequency=freq, run=run, groups=by_group,
          method='One change only. Highest-ranked ready completion vs original. Equal weight per opportunity, paired future streams. 5000 bootstrap replicates by game. Subgroups exploratory. Times from the decision, capped at episode end.'))


if __name__ == '__main__':
    main()
