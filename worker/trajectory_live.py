"""WSL inference service for the fixed trajectory model and full two-stage search."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import multiprocessing
import sys
import time

import numpy as np

from offline_eval import DirectInference, read
from offline_preferences import OUT, ROOT
from racing_player import DEST, LIVE, MOTOR_CLOCK
from search_core import digest, publish
from search_eval import PRESETS
from search_native import LiveSearch, Shadow, time_frame
from search_planner import Planner
from token_state import pack, player_state


class RacingWorker(LiveSearch):
    """Use the same eligibility, two-stage planner and value estimate as the pilot."""
    def __init__(self):
        protocol = read(OUT / 'racing-pilot/protocol.json')
        selected = read(OUT / 'selection.json')['winner']
        path = ROOT / selected['model']
        self.cfg = PRESETS['racing']
        if (selected['sha256'] != protocol['sha256'] or digest(path) != protocol['sha256']
                or asdict(self.cfg) != protocol['preset']):
            raise ValueError('Trajectory checkpoint or search settings changed')
        self.net = DirectInference(path, device='cpu')

    def make_planner(self):
        return Planner(self.net, self.cfg)


_worker = None


def initialize_worker():
    global _worker
    _worker = RacingWorker()


def worker_ready():
    return _worker is not None


def evaluate_next(position, slot):
    return _worker.plan_next(position, slot)


class LiveTrajectory(RacingWorker):
    # LiveSearch.schedule submits this top-level callable to the dedicated CPU process.
    # Its simulated forks sample future orders independently of the player's RNG.
    plan_next = staticmethod(evaluate_next)

    def __init__(self, mode):
        super().__init__()
        self.virtual_clock = mode == MOTOR_CLOCK
        self.virtual_wait = 0.
        self.separate = False  # Submit our trajectory worker, not the legacy raw-model worker.
        self.pending = {}
        self.ahead_stats = {}
        self.episodes = {}
        self.executor = ProcessPoolExecutor(max_workers=1, mp_context=multiprocessing.get_context('spawn'),
                                           initializer=initialize_worker)
        if not self.executor.submit(worker_ready).result():
            raise RuntimeError('Trajectory search worker did not start')

    def step(self, episode, board, target, observation, ids, rows):
        if episode not in self.episodes:
            self.episodes[episode] = (Shadow(), -1)
            self.ahead_stats[episode] = Counter()
        shadow, slot = self.episodes[episode]
        self.virtual_wait = 0.
        started = time.perf_counter()
        valid = shadow.align(observation, board, target, list(ids[ids >= 0]))
        state = player_state(observation, board, target, shadow.history, False)
        # These 44 features per legal action come from the current Unity callback.
        # They are required even on frames when the background state cannot be aligned.
        logits, _ = self.net.arrays(state[None], rows[None], ids[None])
        direct = int(ids[logits[0].argmax()])
        frame = time_frame(int(observation[0]))
        progress, next_slot = self.slot(frame)
        eligible = valid and next_slot > slot and self.eligible(state, ids, logits[0], progress, next_slot)
        chosen, used = self.consume(episode, shadow, ids, next_slot, frame, eligible, direct)
        if used:
            slot = next_slot
        if chosen not in ids[ids >= 0]:
            raise RuntimeError('Illegal action returned to Unity')
        shadow.previous_compute_frames = int(np.ceil((time.perf_counter() - started - self.virtual_wait) * 60))
        shadow.advance(chosen)
        self.episodes[episode] = (shadow, slot)
        if valid:
            self.schedule(episode, shadow, slot, frame)
        return chosen

    def finish(self, episode):
        if episode not in self.episodes:
            return
        shadow, _ = self.episodes.pop(episode)
        stats = self.ahead_stats.pop(episode)
        pending = self.pending.pop(episode, None)
        if pending and not pending[0].cancel():
            last = pending[0].result()
            if last is not None:
                stats.update({k: last[1][k] for k in ('queries', 'branches', 'decisions', 'seconds', 'changed')})
                stats['discarded_at_end'] += 1
        publish(DEST / 'telemetry' / f'{episode}.json', dict(observations=shadow.observations,
                aligned=shadow.valid, mode='motor-clock' if self.virtual_clock else 'wall-clock',
                mismatches=dict(shadow.reasons), search=dict(stats)))

    def shutdown(self):
        self.executor.shutdown(wait=True, cancel_futures=True)


def serve():
    planner = None
    mode = None
    print('ready', flush=True)
    try:
        for line in sys.stdin:
            episode, name, packet = line.rstrip('\r\n').split('\t', 2)
            if name not in (LIVE, MOTOR_CLOCK) or (mode is not None and name != mode):
                raise ValueError('Unexpected search mode')
            if planner is None:
                planner = LiveTrajectory(name)
                mode = name
            if packet == 'prepare':
                reply = 'ready'
            elif packet == 'close':
                planner.finish(episode)
                reply = 'closed'
            else:
                board, target, obs, actions, fields = packet.split('|')
                ids = np.fromstring(actions, sep=',', dtype=np.int16)
                values = np.fromstring(fields, sep=',', dtype=np.float32).reshape(len(ids), 44)
                rows, padded = pack(values, ids)
                chosen = planner.step(episode, int(board), int(target), np.fromstring(obs, sep=',', dtype=np.int32), padded, rows)
                reply = f'{chosen};{1000 * planner.virtual_wait:.4f}' if planner.virtual_clock else str(chosen)
            print(reply, flush=True)
    finally:
        if planner is not None:
            planner.shutdown()


if __name__ == '__main__':
    serve()
