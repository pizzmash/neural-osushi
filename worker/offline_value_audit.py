"""Measure value and action-gap prediction on complete games excluded from learning."""
from collections import defaultdict
import json

import numpy as np
import torch

from offline_model import load_direct
from offline_preferences import BASELINE, OUT, ROOT, SOURCE
from search_core import digest, publish


def errors(prediction, target):
    diff = np.asarray(prediction) - np.asarray(target)
    return dict(n=len(diff), rmse=float(np.sqrt(np.mean(diff**2))), mae=float(np.abs(diff).mean()))


@torch.inference_mode()
def audit():
    torch.set_num_threads(1)
    winner = json.loads((OUT / 'selection.json').read_text())['winner']
    paths = {'round4-soft': BASELINE, 'trajectory': ROOT / winner['model'],
             'q-archive': OUT / 'q-archive/best.pt', 'q-refreshed': OUT / 'q-refreshed/best.pt'}
    if digest(paths['trajectory']) != winner['sha256']:
        raise ValueError('The selected checkpoint changed')
    nets = {name: load_direct(path) for name, path in paths.items()}
    value_rows, pair_rows = defaultdict(list), defaultdict(list)
    seeds = set()
    for path in sorted((SOURCE / 'trajectory4').glob('shard-*.npz')):
        with np.load(path) as data, np.load(OUT / 'features/trajectory4' / path.name) as features:
            sample = np.flatnonzero(data['seeds'] % 13 == 0)
            if len(sample) == 0:
                continue
            seeds.update(map(int, data['seeds'][sample]))
            obs = torch.from_numpy(data['state'][sample])
            actions = torch.from_numpy(data['ids'][sample])
            x = torch.from_numpy(features['x'][sample].astype(np.float32))
            remaining = (10800 - data['frame'][sample].astype(np.int32)) / 60
            value_rows['remaining'].extend(remaining)
            value_rows['target'].extend(data['actual_return'][sample])
            for name in ('round4-soft', 'trajectory'):
                _, value = nets[name](obs, x, actions)
                value_rows[name].extend(100 * value.numpy())

            options = data['options'][sample]
            returns = data['returns'][sample]
            left, right = np.triu_indices(options.shape[1], k=1)
            game, column = np.nonzero((options[:, left] >= 0) & (options[:, right] >= 0))
            first, second = left[column], right[column]
            diff = returns[game, first] - returns[game, second]
            gap = diff.mean(1)
            se = diff.std(1, ddof=1) / np.sqrt(diff.shape[1])
            pair_rows['remaining'].extend(remaining[game])
            pair_rows['gap'].extend(gap)
            pair_rows['clear'].extend(np.abs(gap) - 1.5 * se > 15)
            for name in ('q-archive', 'q-refreshed'):
                _, _, relative = nets[name].estimates(obs, x, actions)
                points = 60 * relative.numpy()
                pair_rows[name].extend(points[game, options[game, first]] - points[game, options[game, second]])

    v = {k: np.asarray(values) for k, values in value_rows.items()}
    q = {k: np.asarray(values) for k, values in pair_rows.items()}
    result = dict(games=len(seeds), roots=len(v['target']), source='trajectory4',
                  models={k: digest(p) for k, p in paths.items()}, groups={})
    for label, limit in (('all', 180), ('last32s', 32)):
        vi, qi = v['remaining'] <= limit, q['remaining'] <= limit
        clear = qi & q['clear']
        methods = {'predict_zero_difference': errors(np.zeros(qi.sum()), q['gap'][qi])}
        for name in ('q-archive', 'q-refreshed'):
            methods[name] = errors(q[name][qi], q['gap'][qi])
            correct = np.sign(q[name][clear]) == np.sign(q['gap'][clear])
            methods[name].update(clear_pairs=int(clear.sum()), direction_agreement=float(correct.mean()))
        result['groups'][label] = dict(action_gaps=methods, remaining_score={
            name: errors(v[name][vi], v['target'][vi]) for name in ('round4-soft', 'trajectory')})
    publish(OUT / 'value-audit.json', result)
    print(json.dumps(result['groups'], indent=2))


if __name__ == '__main__':
    audit()
