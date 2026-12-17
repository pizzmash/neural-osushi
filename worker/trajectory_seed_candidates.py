"""Rank additional seed candidates. Only the independent Windows player measures their scores."""
from pathlib import Path
import json

import numpy as np

from order_rng import CUTS, FISH_BY_ROLL, OrderStream
from planning_env import PlanningEnv as ScreeningKitchen
from token_rollout import Pool


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'results/trajectory-seeds-v1'
FIRST = 12100000


def composition(seeds):
    # Broad windows of possible orders; a changed delivery order can shift later draws.
    stream = OrderStream(np.asarray(seeds).astype(np.uint32, copy=False))
    features = np.zeros((len(seeds), 4, 7))
    rows = np.arange(len(seeds))
    for i in range(176):
        rolls = stream.draw() % len(FISH_BY_ROLL)
        fish = 6 - np.searchsorted(CUTS, rolls, side='right')
        features[rows, i // 44, fish] += 1
    return features.reshape(len(seeds), -1)


def main(lower, extended):
    from search_core import publish
    from offline_model import load_direct
    from train_tokens import make_agent
    import torch

    plan = json.loads((OUT / 'plan.json').read_text())
    target = 'screen-extended.json' if extended else 'screen-low.json' if lower else 'screen.json'
    raw = json.loads((ROOT / 'results/offline-policy-v2/native.json').read_text())
    reference = sorted((r for r in raw if r['model'] == plan['model']), key=lambda r: r['seed'])
    seeds = np.array([r['seed'] for r in reference])
    actual = np.array([r['score'] for r in reference])
    pool = Pool(128, 2)
    try:
        torch.set_num_threads(1)
        ck = ROOT / 'results/offline-policy-v2/trajectory/best.pt'
        from search_core import digest
        if digest(ck) != plan['sha256']:
            raise ValueError('Changed model')
        decide = make_agent(load_direct(ck, 'cuda'), 'cuda', 'greedy', None, torch)
        def projected(ids):
            return np.concatenate([pool.run(ids[k:k + pool.n], False, decide)[0][:, 0]
                                   for k in range(0, len(ids), pool.n)])
        predicted = projected(seeds)
        x = composition(seeds)
        half = len(seeds) // 2
        mean = x[:half].mean(0)
        centered = x[:half] - mean
        beta = np.linalg.solve(centered.T @ centered + 500 * np.eye(x.shape[1]),
                               centered.T @ (actual[:half] - actual[:half].mean()))
        corr = lambda a,b: float(np.corrcoef(a, b)[0,1])
        quality = dict(heldout_n=len(seeds)-half,
                       composition_correlation=corr((x[half:]-mean) @ beta, actual[half:]),
                       projected_correlation=corr(predicted[half:], actual[half:]),
                       mean_absolute_error=float(np.abs(predicted[half:] - actual[half:]).mean()))
        print('Calibration', quality, flush=True)
        if quality['projected_correlation'] < .25:
            publish(OUT / target, dict(calibration=quality, sha256=plan['sha256'], candidates=[]))
            return
        first = FIRST + (131072 if extended else 65536 if lower else 0)
        universe = np.arange(first, first + (524288 if extended else 65536))
        if quality['composition_correlation'] > .15:
            rough = (composition(universe) - mean) @ beta
            sort_key = rough if lower else -rough
            ordered = np.argsort(sort_key, kind='stable')
            take = 8192 if extended else 1024 if lower else 4096
            best = ordered[:take]
            rest = ordered[take:65536] if extended else np.setdiff1d(np.arange(len(universe)), best)
            sample = universe[np.r_[best, np.random.default_rng(4242).choice(rest, take, replace=False)]]
        else:
            sample = universe[:8192]
        scores = projected(sample)
        keep = 24 if extended else 16 if lower else 64
        order = np.lexsort((sample, scores if lower else -scores))[:keep]
        result = dict(calibration=quality, universe=len(universe), projected=len(sample), sha256=plan['sha256'],
                      candidates=[dict(seed=int(sample[i]), projection=int(scores[i])) for i in order])
        publish(OUT / target, result)
        print('Selected', len(order), 'projection range', min(scores[order]), max(scores[order]), flush=True)
    finally:
        pool.close()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--lower', action='store_true', help='Choose a separate group for the low tail.')
    mode.add_argument('--extended', action='store_true', help='Target scores strictly above 8,200 on a disjoint seed range.')
    args = parser.parse_args()
    main(args.lower, args.extended)
