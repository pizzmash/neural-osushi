"""Audit last-rice decisions from the frozen phase-one archive. No policy changes."""
from collections import Counter
import argparse
import multiprocessing as mp

import numpy as np

from phase1_replay import OUT as SOURCE, Monitor, read, write, sha, RICE, NORI, END_FRAME

OUT = SOURCE.parent / 'phase2' / 'last-rice'
SAMPLE = 10_000


def ready(e, a):
    f = a // 4
    return (a < 28 and (f >= 3 or f in e.fillets)
            and (f not in (3, 4) or (e.stock[NORI] and not e.refilling[NORI])))


def audit(job):
    seed, moves, score = job
    e = Monitor(seed)
    rows = []
    pending = None
    for i, a in enumerate(moves):
        if e.board < 0:
            pending = None
            if a < 28 and e.stock[RICE] == 1 and not e.refilling[RICE]:
                completions = [k for k in e.actions()
                               if ready(e, k) and len(e.given[k % 4]) == 2]
                pending = dict(seed=seed, idx=i, action=a, ready=bool(ready(e, a)),
                               frame=e.frame, completed=len(e.given[a % 4]) == 2,
                               options=completions, same=any(k//4 == a//4 for k in completions))
        old = e.deliveries
        e.step(a)
        if pending is not None and e.deliveries > old:
            assert e.stock[RICE] == 0 and e.deliveries == old + 1 and not e.wrong
            pending['placed'] = e.placed[-1]
            rows.append(pending)
            pending = None
    assert e.frame == END_FRAME and e.points == score
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--late-check',action='store_true')
    args = parser.parse_args()
    dest = OUT/'late-check' if args.late_check else OUT
    spec = read(SOURCE/'protocol.json')
    offset = SAMPLE if args.late_check else 0
    first = spec['first'] + offset
    assert SAMPLE % spec['part'] == 0 and SAMPLE + offset <= spec['count']
    records = []
    with mp.get_context('fork').Pool(6) as pool:
        for start in range(first, first + SAMPLE, spec['part']):
            src = SOURCE/'games'/f'{start}.npz'
            meta = read(src.with_suffix('.json'))
            assert meta['sha256'] == sha(src) and meta['model'] == spec['model']
            with np.load(src) as game:
                moves = game['actions'].tobytes()
                ptr = game['ptr']
                scores = game['metrics'][:, list(game['names']).index('score')]
                jobs = [(int(seed), moves[l:r], int(score)) for seed,l,r,score in
                        zip(game['seed'], ptr, ptr[1:], scores)]
            for rows in pool.map(audit, jobs, chunksize=32):
                records.extend(rows)
            print(start, len(records), flush=True)
    eligible = [r for r in records if r['options']]
    missed = [r for r in eligible if not r['completed']]
    summary = dict(model=spec['model'], first=first, games=SAMPLE,
                   last_served=len(records), available=len(eligible), skipped=len(missed),
                   games_skipped=len({r['seed'] for r in missed}),
                   same_fish_skipped=sum(r['same'] for r in missed),
                   original_ready=sum(r['ready'] for r in missed),
                   skipped_per_game=dict(Counter(Counter(r['seed'] for r in missed).values())),
                   late=sum(r['frame']>=END_FRAME-600 for r in missed))
    if args.late_check:
        missed = [r for r in missed if r['frame'] >= END_FRAME-30*60]
        summary['late_30_subset'] = len(missed)
    write(dest/'skips.json', missed)
    write(dest/'frequency.json', summary)
    print(summary)


if __name__ == '__main__':
    main()
