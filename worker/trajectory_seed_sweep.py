"""Find native score extrema for the fixed, search-free trajectory policy."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path

from offline_player import locked_names
from token_native import ROOT, Predictor, run_player
from trial import RESULT
from watch import working_player


OUT = ROOT / 'results/trajectory-seeds-v1'
CACHE = ROOT / 'captures/trajectory-seeds-v1'
ARCHIVE = ROOT / 'results/offline-policy-v2/native.json'
SELECTED = ROOT / 'results/offline-policy-v2/selection.json'
FRESH_START = 12010000


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def save(path, doc):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(doc, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def compact(row, group):
    logdir = ROOT / Path(row['path'].replace('\\', '/'))
    native = read(logdir / 'result.json')
    if (native['visible'] or row['audio'] != 'muted' or not row['charged'] or not row['bridge_ms']
            or row['decisions'] != len(row['bridge_ms']) or row['served'] <= 0
            or (native['seed'], native['score']) != (row['seed'], row['score'])):
        raise ValueError(f'Invalid native episode {logdir.name}')
    results = RESULT.findall((logdir / 'player.log').read_text(encoding='utf-8', errors='replace'))
    if len(results) != 1 or (int(results[0][0]), int(results[0][2])) != (row['seed'], row['score']):
        raise ValueError(f'Unity result mismatch {logdir.name}')
    return dict(group=group, seed=row['seed'], score=row['score'], served=row['served'],
                incorrect=row['incorrect'], decisions=row['decisions'], capture=logdir.name,
                seconds=row['seconds'])


def prepare(model, archive):
    path = OUT / 'plan.json'
    winner = read(SELECTED)['winner']
    if path.exists():
        result = read(path)
        if result['model'] != model or result['sha256'] != winner['sha256']:
            raise ValueError('Different model in saved plan')
        return result
    used = {r['seed'] for r in archive}
    historical = defaultdict(list)
    for file in (ROOT / 'captures/cadence').glob('*/result.json'):
        row = read(file)
        if not row['visible'] and row['fish'] == 0 and row['seed'] not in used:
            historical[row['seed']].append(row['score'])
    def rank(seed):
        scores = sorted(historical[seed], reverse=True)
        return -scores[0], -(scores + [0])[1], seed
    chosen = sorted(historical, key=rank)[:96]
    fresh = list(range(FRESH_START, FRESH_START + 256))
    if (set(fresh) & (used | set(historical))) or len(chosen) != 96:
        raise ValueError('Fresh or high-score seed selection did not match the design')
    result = dict(model=model, sha256=winner['sha256'], reference_sha256=hashlib.sha256(ARCHIVE.read_bytes()).hexdigest(),
                  search=False, headless=True, audio='muted', charge_latency=True, workers=4,
                  fresh=fresh, historical=[dict(seed=s, prior_peak=max(historical[s])) for s in chosen])
    save(path, result)
    return result


def extrema(rows):
    lo = min(r['score'] for r in rows)
    hi = max(r['score'] for r in rows)
    return dict(n=len(rows), minimum=lo, min_seeds=sorted({r['seed'] for r in rows if r['score'] == lo}),
                maximum=hi, max_seeds=sorted({r['seed'] for r in rows if r['score'] == hi}),
                exactly_8200=sorted({r['seed'] for r in rows if r['score'] == 8200}),
                over_8200=sorted({r['seed'] for r in rows if r['score'] > 8200}))


def main(mode):
    if os.name != 'nt':
        raise RuntimeError('Use the Windows Python for the real player')
    _, model = locked_names()
    archive = [r for r in read(ARCHIVE) if r['model'] == model]
    plan = prepare(model, archive)
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != plan['reference_sha256']:
        raise ValueError('Historical results have changed')
    initial = [compact(r, 'archive') for r in archive] if mode != 'candidates' else []
    jobs = [('historical', item['seed']) for item in plan['historical']] + [('fresh', s) for s in plan['fresh']]
    if mode in ('candidates', 'final'):
        screen = read(OUT / 'screen.json')
        if screen['sha256'] != plan['sha256']:
            raise ValueError('Different checkpoint for additional candidates')
        extra = [('screened-high', r['seed']) for r in screen['candidates']]
        low_file = OUT / 'screen-low.json'
        if low_file.exists():
            low = read(low_file)
            if low['sha256'] != plan['sha256']:
                raise ValueError('Different checkpoint for lower candidates')
            extra.extend(('screened-low', r['seed']) for r in low['candidates'])
        extended_file = OUT / 'screen-extended.json'
        if extended_file.exists():
            extended = read(extended_file)
            if extended['sha256'] != plan['sha256']:
                raise ValueError('Different checkpoint for extended candidates')
            extra = [('screened-extra', r['seed']) for r in extended['candidates']] + extra
        tail_file = OUT / 'screen-tail.json'
        if tail_file.exists():
            tail = read(tail_file)
            if tail['sha256'] != plan['sha256']:
                raise ValueError('Different checkpoint for final candidates')
            extra = [('screened-tail', r['seed']) for r in tail['candidates']] + extra
        jobs = extra if mode == 'candidates' else jobs + extra
    if not jobs:
        print('No candidate seeds passed the screening checks.')
        return
    folder = working_player()
    bridge = Predictor()
    def one(job):
        group, seed = job
        path = CACHE / f'{group}-{seed}.json'
        if path.exists():
            row = read(path)
        else:
            row = run_player(folder, seed, model, bridge, visible=False, audio=False, charge_latency=True)
            row.update(model=model, sha256=plan['sha256'])
            save(path, row)
        if (row['seed'], row['model'], row['sha256']) != (seed, model, plan['sha256']):
            raise ValueError(f'Mismatched cached trial {seed}')
        return compact(row, group)
    try:
        with ThreadPoolExecutor(2 if mode == 'candidates' else 4) as pool:
            futures = [pool.submit(one, job) for job in jobs]
            rows = []
            for future in as_completed(futures):
                row = future.result()
                rows.append(row)
                if row['score'] >= 8200 or len(rows) % 32 == 0:
                    print('Completed', len(rows), '/', len(jobs), 'range', min(r['score'] for r in rows),
                          max(r['score'] for r in rows), 'latest', row['seed'], row['score'], flush=True)
            if mode == 'candidates':
                print('Additional candidates', extrema(rows), flush=True)
                return
            primary = initial + rows
            summary = extrema(primary)
            if len({r['seed'] for r in primary}) != len(primary):
                raise ValueError('Duplicate seeds in the main survey')
            confirm = [summary['max_seeds'][0], summary['min_seeds'][0]]
            if mode == 'final':
                best_highs = sorted((r for r in primary if r['score'] > 8200),
                                    key=lambda r: (-r['score'], r['seed']))
                confirm.extend(r['seed'] for r in best_highs[:6])
                confirm.extend(summary['exactly_8200'][:1])
            repeats = list(pool.map(one, [('repeat', s) for s in dict.fromkeys(confirm)]))
            if mode == 'final':
                # Show how often a viewer can reproduce the peak if the first repeat differs.
                peak_seed = summary['max_seeds'][0]
                if next(r['score'] for r in repeats if r['seed'] == peak_seed) != summary['maximum']:
                    repeats.extend(pool.map(one, [(f'repeat{n}', peak_seed) for n in (2, 3, 4)]))
                seen = {r['capture'] for r in repeats}
                for path in sorted(CACHE.glob('repeat-*.json')):
                    row = compact(read(path), 'repeat')
                    if row['capture'] not in seen:
                        repeats.append(row)
                        seen.add(row['capture'])
    finally:
        bridge.close()
    rows = sorted(primary, key=lambda r: r['seed'])
    save(OUT / 'scores.json', dict(sha256=plan['sha256'], rows=rows, repeats=repeats))
    result = dict(primary=summary, all_observed=extrema(primary + repeats), repeats=repeats,
                  unique_seeds=len(primary), extra_measurements=len(repeats),
                  groups={label: extrema([r for r in primary if r['group']==label])
                          for label in sorted({r['group'] for r in primary})},
                  incorrect=sum(r['incorrect'] for r in primary + repeats))
    save(OUT / 'summary.json', result)
    print('Extrema', result, flush=True)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('main', 'candidates', 'final'), nargs='?', default='main')
    main(parser.parse_args().mode)
