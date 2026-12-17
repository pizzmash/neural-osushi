"""Spectate trajectory with background two-stage search, or check it in the native player."""
from concurrent.futures import ThreadPoolExecutor
import json
import subprocess
import threading

from token_native import ROOT, Predictor, run_player


LIVE = '@trajectory/racing'
MOTOR_CLOCK = '@trajectory/racing~pclock/trajectory'
DEST = ROOT / 'results/trajectory-live-v1'


class RacingPredictor(Predictor):
    def __init__(self):
        from wsl_runtime import wsl_python
        cmd = wsl_python("worker/trajectory_live.py")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8')
        self.lock = threading.Lock()
        self.last_episode = None
        if self.proc.stdout.readline().strip() != 'ready':
            self.close()
            raise RuntimeError('Trajectory predictor did not start')

    def request(self, episode, name, line, timed=False):
        answer = super().request(episode, name, line, timed)
        if line == 'close':
            self.last_episode = episode
        return answer


def watch_model(folder, seed, count, audio):
    from experiment import save
    from trial import EpisodeStopped
    bridge = RacingPredictor()
    try:
        for current in range(seed, seed + count):
            row = run_player(folder, current, LIVE, bridge, visible=True, audio=audio)
            record = DEST / 'telemetry' / f'{bridge.last_episode}.json'
            work = json.loads(record.read_text())['search']
            save(ROOT / 'captures' / f'watch-distilled-racing-{current}.json',
                 dict(row, model=LIVE, telemetry=str(record.relative_to(ROOT))))
            print(f"Score {row['score']} | Search used {work.get('used', 0)} | Actions changed {work.get('used_changes', 0)}", flush=True)
    except EpisodeStopped as stopped:
        print(stopped)
    finally:
        bridge.close()


def validate():
    from experiment import save
    from offline_player import locked_names
    from watch import working_player
    from search_report import pair
    import numpy as np

    _, model = locked_names()
    archive = ROOT / 'results/offline-policy-v2/native.json'
    reference = {r['seed']: r for r in json.loads(archive.read_text()) if r['model'] == model}
    folder = working_player()
    DEST.mkdir(exist_ok=True)
    first = min(reference)
    arms = [('motor-clock', MOTOR_CLOCK, 12), ('wall-clock-fast', LIVE, 2)]

    def run(jobs):
        bridge = RacingPredictor()
        try:
            for label, mode, seed in jobs:
                output = DEST / f'{label}-{seed}.json'
                if output.is_file():
                    continue
                row = run_player(folder, seed, mode, bridge, visible=False, audio=False, charge_latency=True)
                save(output, dict(row, mode=mode))
                print(label, seed, row['score'], flush=True)
        finally:
            bridge.close()

    report = dict(reference='results/offline-policy-v2/native.json', model=model, arms={})
    for label, mode, count in arms:
        jobs = [(label, mode, seed) for seed in range(first, first + count)]
        # Each concurrent player has a separate inference service and an isolated search worker.
        if any(not (DEST / f'{label}-{s}.json').is_file() for _, _, s in jobs):
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(run, (jobs[::2], jobs[1::2])))
        rows, controls, work = [], [], []
        for _, _, seed in jobs:
            row = json.loads((DEST / f'{label}-{seed}.json').read_text())
            control = reference[seed]
            if (row['seed'] != seed or row['mode'] != mode or row['audio'] != 'muted' or not row['charged']
                    or not control['charged'] or not row['served'] or not row['bridge_ms']):
                raise RuntimeError('Native trial did not complete with the expected settings')
            telemetry = json.loads((DEST / 'telemetry' / (row['episode'] + '.json')).read_text())
            if telemetry['observations'] != row['decisions'] or telemetry['mode'] != ('motor-clock' if mode == MOTOR_CLOCK else 'wall-clock'):
                raise ValueError('Mismatch between search telemetry and real player decisions')
            work.append(telemetry['search'])
            rows.append(row)
            controls.append(control)
        stats = {key: sum(t.get(key, 0) for t in work)
                 for key in ('scheduled', 'queries', 'branches', 'used', 'used_changes', 'not_ready', 'unmatched')}
        report['arms'][label] = dict(n=count, mean=float(np.mean([r['score'] for r in rows])),
            baseline=float(np.mean([r['score'] for r in controls])), paired=pair(rows, controls),
            decisions=sum(r['decisions'] for r in rows), wrong=sum(r['incorrect'] for r in rows),
            bridge_ms_p95=float(np.quantile(np.concatenate([r['bridge_ms'] for r in rows]), .95)),
            top=max(([r['score'], r['seed']] for r in rows)), **stats)
        print(label, report['arms'][label], flush=True)
    save(DEST / 'validation.json', report)


if __name__ == '__main__':
    validate()
