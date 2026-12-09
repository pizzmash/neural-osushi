"""Paired pilot of the locked trajectory checkpoint with the archived two-stage search."""
import argparse
from dataclasses import asdict
import time

import numpy as np

from offline_eval import DirectInference, freeze, read
from offline_preferences import OUT, ROOT, SOURCE
from search_core import digest, publish
from search_eval import PRESETS, describe, play
from search_report import pair


DEST = OUT / 'racing-pilot'
PARTS = SOURCE / 'final/search-parts'


class SearchInference(DirectInference):
    def observe(self, group):
        # Match the maximum inference batch size of the archived raw Transformer.
        if len(group) <= 384:
            return super().observe(group)
        observe = super().observe
        chunks = [observe(group[start:start + 384]) for start in range(0, len(group), 384)]
        return tuple(np.concatenate(arrays) for arrays in zip(*chunks))


def settings():
    selected = read(OUT / 'selection.json')['winner']
    previous = read(SOURCE / 'selection.json')
    racing = PRESETS['racing']
    model = ROOT / selected['model']
    if digest(model) != selected['sha256'] or asdict(racing) != previous['parameters']:
        raise ValueError('The checkpoint or two-stage search budget changed')
    config = []
    for part in range(3):
        source = PARTS / f'part-{part}.json'
        archived = read(source)['config']
        if (archived['sha256'] != previous['online_sha256'] or archived['parameters'] != asdict(racing)
                or archived['batch'] != 32 or 'leaf_sha256' in archived):
            raise ValueError(f'Archived conditions differ in {source}')
        config.append(dict(first=archived['first_seed'], count=32, salt=archived['search_salt'],
                           source=str(source.relative_to(ROOT)), source_sha256=digest(source)))
    return model, dict(model=selected['model'], sha256=selected['sha256'], reference_sha256=previous['online_sha256'],
                       preset=asdict(racing), blocks=config)


def run_block(index):
    model, protocol = settings()
    if protocol != read(DEST / 'protocol.json'):
        raise ValueError('Different pilot conditions')
    block = protocol['blocks'][index]
    seeds = range(block['first'], block['first'] + block['count'])
    predictor = SearchInference(model)
    trajectory_only = read(OUT / 'historical/trajectory.json')
    previous = {row['seed']: row['score'] for row in trajectory_only['rows']}
    control, _ = play(predictor, PRESETS['policy'], seeds)
    if (trajectory_only['config']['sha256'] != protocol['sha256'] or
            any(row['score'] != previous[row['seed']] for row in control)):
        raise ValueError('No-search control failed to reproduce the archived trajectory scores')
    start = time.perf_counter()
    rows, stats = play(predictor, PRESETS['racing'], seeds, block['salt'])
    publish(DEST / f'part-{index}.json', dict(config=block, model_sha256=protocol['sha256'],
            direct_control_matched=len(control), seconds=time.perf_counter() - start, rows=rows, stats=stats))
    print('Completed', index, len(rows), flush=True)


def summarize():
    _, protocol = settings()
    sources = read(DEST / 'protocol.json')
    if protocol != sources:
        raise ValueError('Changed protocol')
    current, old_search = [], []
    queries = branches = changes = 0
    for idx, block in enumerate(protocol['blocks']):
        result = read(DEST / f'part-{idx}.json')
        old = read(ROOT / block['source'])['rows'][:block['count']]
        seeds = list(range(block['first'], block['first'] + block['count']))
        if (result['config'] != block or result['model_sha256'] != protocol['sha256']
                or result['direct_control_matched'] != len(seeds)
                or any([row['seed'] for row in rows] != seeds for rows in (old, result['rows']))):
            raise ValueError('Incomplete or mismatched search games')
        current.extend(result['rows'])
        old_search.extend(old)
        queries += result['stats']['queries']
        branches += result['stats']['branches']
        changes += result['stats']['changed']
    def matched(path, sha):
        records = read(path)
        if records['config']['sha256'] != sha:
            raise ValueError(f'Changed score reference {path}')
        rows = {r['seed']: r for r in records['rows']}
        return [rows[r['seed']] for r in current]
    direct = matched(OUT / 'historical/trajectory.json', protocol['sha256'])
    former = matched(SOURCE / 'final/pure.json', protocol['reference_sha256'])
    report = dict(n=len(current), stats={name: describe(rows) for name, rows in (
        ('round4', former), ('trajectory', direct), ('round4_search', old_search), ('trajectory_search', current))},
        vs_round4_search=pair(current, old_search), vs_trajectory=pair(current, direct),
        queries=queries, branches=branches, changed=changes)
    publish(DEST / 'result.json', report)
    print({name: values['mean'] for name, values in report['stats'].items()}, flush=True)
    print(report['vs_round4_search'], report['vs_trajectory'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare', 'run', 'summary'))
    parser.add_argument('--block', type=int, choices=(0, 1, 2), default=0)
    args = parser.parse_args()
    if args.action == 'prepare':
        freeze(DEST / 'protocol.json', settings()[1])
    elif args.action == 'run':
        run_block(args.block)
    else:
        summarize()
