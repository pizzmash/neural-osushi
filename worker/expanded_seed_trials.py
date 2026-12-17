"""Check selected seeds in the ranking-disabled local player and verify its logs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
from pathlib import Path

from experiment import save
from offline_player import locked_names
from token_native import Predictor, ROOT, run_player
from trajectory_seed_sweep import compact, read
from watch import working_player


STUDY = ROOT / 'results/expanded-strategy'
OUT = STUDY / 'native-seeds'


def trim_events(log):
    events = []
    last_action = None
    for line in log.splitlines():
        if line.startswith('SUSHI event '):
            action, _, state, _ = line[12:].split('|', 3)
            last_action = int(action), int(state.split(',', 1)[0])
        if line.startswith('SUSHI first-cut '):
            fish, new, trimmed, action = line.split()[-1].split('|')
            if (new, trimmed, action) == ('True', 'True', '32'):
                assert last_action and last_action[0] == 32
                events.append(dict(fish=('tuna', 'salmon')[int(fish)], remaining_ms=last_action[1]))
    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('seeds', type=int, nargs='+')
    parser.add_argument('--paired', action='store_true')
    parser.add_argument('--architecture', choices=('expanded-mc','expanded-paired','expanded-phase4'), default='expanded-mc')
    parser.add_argument('--trial', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=1)
    args = parser.parse_args()
    if args.trial < 1 or args.repeat < 1:
        parser.error('Trial numbers and repeat counts must be positive')
    stage = args.architecture.removeprefix('expanded-')
    weights = 'best.pt' if stage == 'mc' else 'candidate.pt'
    student_hash = read(STUDY/stage/'result.json')['sha256']
    assert student_hash == hashlib.sha256((STUDY/stage/weights).read_bytes()).hexdigest()
    models = {args.architecture: f'../expanded-strategy/{stage}/{weights}'}
    if args.paired:
        models['trajectory'] = locked_names()[1]
    folder = working_player()
    bridge = Predictor()

    def play(seed, label, trial_number):
        path = OUT / f'{seed}-{label}-{trial_number}.json'
        name = models[label]
        identity = hashlib.sha256((ROOT/'results/token-policy-v1'/name).read_bytes()).hexdigest()
        if path.exists():
            cached = read(path)
            assert cached['sha256'] == identity and cached['seed'] == seed
            return cached
        trial = run_player(folder, seed, name, bridge, visible=False, audio=False, charge_latency=True)
        row = compact(trial, label)
        log = (ROOT / Path(trial['path']) / 'player.log').read_text(encoding='utf-8', errors='replace')
        row.update(sha256=identity, trial=trial_number, fresh_returns=trim_events(log),
                   charged=trial['charged'], audio=trial['audio'])
        save(path, row)
        return row

    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            tasks = [pool.submit(play, seed, label, trial_number)
                     for trial_number in range(args.trial, args.trial + args.repeat)
                     for seed in dict.fromkeys(args.seeds) for label in models]
            for task in as_completed(tasks):
                row = task.result()
                print(row['seed'], row['group'], row['trial'], row['score'], row['fresh_returns'], flush=True)
    finally:
        bridge.close()


if __name__ == '__main__':
    main()
