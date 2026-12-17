"""Paired, inference-only ablation of leaving immediately after a fresh trim."""
import argparse
import multiprocessing as mp
from collections import Counter

import numpy as np
import torch

from expanded_strategy_study import RUN, REF
from fresh_trim_train import Pool, digest, saved
from offline_eval import freeze
from planning_env import END_FRAME, HZ, RICE, PlanningEnv
from search_core import publish
from search_report import interval, pair, read
from train_tokens import make_agent


OUT = RUN / 'trim-audit'
STUDENT = RUN / 'mc/best.pt'
FIRST, COUNT, BATCH = 82300000, 8192, 128


class MeasuredEnv(PlanningEnv):
    """Time the underlying work even when a single strategic action cuts and serves."""

    def __init__(self, seed):
        super().__init__(trim_decisions=True)
        self.reset(seed)
        self.service = self.refill_wait = self.idle = 0
        self.slices = self.slices_without_rice = 0
        self.fresh_visits = [0, 0]
        self.returns = []
        self.uncut_trims = {}

    def _serve(self, fish, plate):
        start = self.frame
        super()._serve(fish, plate)
        self.service += self.frame - start

    def _stage_for_rice(self):
        start = self.frame
        super()._stage_for_rice()
        self.refill_wait += self.frame - start

    def _wait_for_stock(self, resource):
        start = self.frame
        ready = super()._wait_for_stock(resource)
        self.refill_wait += self.frame - start
        return ready

    def cut(self, fish):
        self.slices += 1
        self.slices_without_rice += self.stock[RICE] == 0
        if fish in self.uncut_trims:
            event = self.uncut_trims.pop(fish)
            event['cut_after_s'] = (self.frame - event['frame']) / HZ
        super().cut(fish)

    def measure(self, actions):
        for index, action in enumerate(actions):
            start = self.frame
            if self.first_cut_ticks is not None and self.visit_trim:
                self.fresh_visits[self.board] += 1
                if action == 32:
                    event = dict(index=index, frame=start, fish=self.board, rice=self.stock[RICE],
                                 prep=self.intent is None, cut_after_s=None)
                    self.returns.append(event)
                    self.uncut_trims[self.board] = event
            self.step(action)
            if action == 31:
                self.idle += self.frame - start
        assert self.frame == END_FRAME and self.service >= self.refill_wait
        # The first decision starts at frame 1. Board entry, slicing and exit
        # consume the part of the active interval outside serving and idle.
        return dict(score=self.points, delivered=self.deliveries, slices=self.slices,
                    slices_no_rice=self.slices_without_rice, fresh_visits=self.fresh_visits,
                    returns=self.returns, prep_s=(END_FRAME-1-self.service-self.idle)/HZ,
                    service_s=(self.service-self.refill_wait)/HZ,
                    refill_wait_s=self.refill_wait/HZ, idle_s=self.idle/HZ)


def replay(job):
    seed, actions = job
    return MeasuredEnv(seed).measure(actions)


def measure(pool, workers, net, seeds, *, block=False):
    agent = make_agent(net, 'cuda', 'greedy', None, torch)
    results = []
    for at in range(0, len(seeds), BATCH):
        batch = seeds[at:at+BATCH]
        traces = [[] for _ in range(BATCH)]

        def decide(state, features, actions, groups):
            chosen, _, _ = agent(state, features, actions)
            rows = np.arange(len(groups))
            if block:
                # Token 39 marks a newly trimmed slab with zero slices on this
                # visit. Keep the full candidate set at all other decisions.
                mask = (state[:, 0, 39] > 0) & (actions[rows, chosen] == 32)
                assert (actions[mask] == 33).any(axis=1).all()
                chosen[mask] = (actions[mask] == 33).argmax(axis=1)
            for i, action in zip(groups, actions[rows, chosen]):
                traces[i].append(int(action))
            return chosen, None, None

        padded = batch + [batch[-1]] * (BATCH - len(batch))
        metrics, _ = pool.run(padded, False, decide, indexed=True)
        measured = workers.map(replay, zip(batch, traces), chunksize=16)
        for seed, trace, row, values in zip(batch, traces, measured, metrics):
            original = dict(zip(pool.metrics, values.tolist()))
            assert row['score'] == original['score'] and row['delivered'] == original['delivered']
            assert sum(row['fresh_visits']) == original['fresh_entries']
            assert len(row['returns']) == original['fresh_returns']
            assert abs(row['idle_s'] - original['wait_s']) < 1e-7
            row.update(seed=seed, actions=trace, prep=original['prep'], bonus=original['bonus_points'],
                       prep_ahead=original['prep_beyond_open_demand'], reentry=original['reentry_returns'])
            results.append(row)
        if len(results) % 2048 == 0 or len(results) == len(seeds):
            print('measured', len(results), '/', len(seeds), flush=True)
    return results


def profile(rows):
    keys = ('score', 'delivered', 'slices', 'slices_no_rice', 'prep', 'prep_ahead',
            'prep_s', 'service_s', 'refill_wait_s', 'idle_s', 'bonus', 'reentry')
    return {key:float(np.mean([r[key] for r in rows])) for key in keys}


def force_first_slice(pool, workers, net, normal):
    # Deterministic inference: no intervention is needed before the first
    # freshly trimmed slab that the normal policy would leave without slicing.
    changed = [r for r in normal if r['returns']]
    forced = measure(pool, workers, net, [r['seed'] for r in changed], block=True)
    for a,b in zip(changed, forced):
        i = a['returns'][0]['index']
        assert a['seed'] == b['seed'] and not b['returns']
        assert a['actions'][:i] == b['actions'][:i] and b['actions'][i] == 33
    return forced


def summarize(normal, forced, reference=None):
    overrides = {r['seed']:r for r in forced}
    blocked = [overrides.get(r['seed'], r) for r in normal]
    used = [r for r in normal if r['returns']]
    denied = [overrides[r['seed']] for r in used]
    assert len(used) == len(forced) == len(overrides)
    events = [event for row in used for event in row['returns']]
    cuts = [e['cut_after_s'] for e in events if e['cut_after_s'] is not None]
    by_fish = {}
    for f, name in enumerate(('tuna', 'salmon')):
        by_fish[name] = dict(visits=sum(r['fresh_visits'][f] for r in normal),
                             returns=sum(e['fish'] == f for e in events))
    changes = {}
    for key in ('prep_s', 'service_s', 'refill_wait_s', 'idle_s', 'slices', 'delivered', 'bonus'):
        delta = [a[key]-b[key] for a,b in zip(used, denied)]
        changes[key] = dict(delta=float(np.mean(delta)), ci=interval(delta))
    groups = dict(allowed=profile(normal), blocked=profile(blocked))
    if reference is not None:
        groups['trajectory'] = profile(reference)
    late = [e for e in events if e['frame'] >= END_FRAME - 30*HZ]
    return dict(sha256=digest(STUDENT), first=normal[0]['seed'], n=len(normal), by_fish=by_fish,
                count_per_game=dict(Counter(len(r['returns']) for r in normal)),
                with_rice_empty=sum(e['rice']==0 for e in events),
                from_prep=sum(e['prep'] for e in events), later_cut=len(cuts),
                last30=dict(returns=len(late), later_cut=sum(e['cut_after_s'] is not None for e in late)),
                median_seconds_remaining=float(np.median([(END_FRAME-e['frame'])/HZ for e in events])),
                median_seconds_until_cut=float(np.median(cuts)) if cuts else None,
                allowed_minus_blocked=pair(normal, blocked),
                affected_allowed_minus_blocked=pair(used, denied), affected_changes=changes,
                all_games=groups,
                affected_games=dict(allowed=profile(used), blocked=profile(denied)))


def confirm(pool, workers):
    target = OUT/'confirmation'
    first, count, chunk = 83000000, 32768, 2048
    config = dict(first=first, count=count, chunk=chunk, sha256=digest(STUDENT),
                  intervention='Replace return with slice only immediately after a new trim',
                  outcome='Mean paired score, allowed minus blocked, all games')
    freeze(target/'protocol.json', config)
    net = saved(STUDENT)
    normal, forced = [], []
    for start in range(first, first+count, chunk):
        path = target/f'{start}.json'
        if not path.exists():
            print('confirmation', start, flush=True)
            rows = measure(pool, workers, net, list(range(start, start+chunk)))
            denied = force_first_slice(pool, workers, net, rows)
            for row in rows + denied:
                del row['actions']
            publish(path, dict(config=config, normal=rows, forced=denied))
        data = read(path)
        assert data['config'] == config
        assert [r['seed'] for r in data['normal']] == list(range(start, start+chunk))
        normal.extend(data['normal'])
        forced.extend(data['forced'])
    result = summarize(normal, forced)
    publish(target/'result.json', result)
    print(result['allowed_minus_blocked'], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--confirm', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    assert digest(STUDENT) == read(RUN/'mc/result.json')['sha256']
    seeds = list(range(FIRST, FIRST+COUNT))
    pool = Pool(BATCH, 6, trim_decisions=True, preserve_parent=True)
    try:
        with mp.get_context('fork').Pool(3) as workers:
            if args.confirm:
                confirm(pool, workers)
                return

            def original(name, path):
                print(name, flush=True)
                cache = OUT / (name+'.json')
                if not cache.exists():
                    rows = measure(pool, workers, saved(path), seeds)
                    publish(cache, dict(sha256=digest(path), rows=rows))
                data = read(cache)
                assert data['sha256'] == digest(path)
                archived = read(RUN/'scores'/f'{digest(path)}-{FIRST}-{COUNT}.json')
                assert len(data['rows']) == len(archived) == COUNT
                for seed, row, old in zip(seeds, data['rows'], archived):
                    assert seed == row['seed'] == old['seed'] and row['score'] == old['score']
                    assert len(row['returns']) == old['fresh_returns']
                return data['rows']

            normal = original('allowed', STUDENT)
            forced = force_first_slice(pool, workers, saved(STUDENT), normal)
            publish(OUT/'blocked-affected.json', dict(sha256=digest(STUDENT), rows=forced))
            reference = original('trajectory', REF)
    finally:
        pool.close()
    publish(OUT/'result.json', summarize(normal, forced, reference))


if __name__ == '__main__':
    main()
