"""Verify the selected weights and run them with the existing local Steam player bridge."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from token_native import Predictor,run_player

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/offline-policy-v2'
TOKEN=ROOT/'results/token-policy-v1'


def read(path):
    return json.loads(path.read_text())


def bridge_name(path):
    return os.path.relpath(ROOT/path,TOKEN).replace('\\','/')


def locked_models():
    if (OUT/'protocol.json').exists() or (OUT/'selection.json').exists():
        protocol = read(OUT/'protocol.json')
        selection = read(OUT/'selection.json')
        winner = selection['winner']
        pairs = [(protocol['baseline'], selection['reference']), (winner['model'], winner['sha256'])]
    else:
        # The public release already pins both checkpoints in its integrity manifest.
        manifest = read(OUT.parent / 'checksums.json')
        pairs = [('results/' + path, manifest[path]) for path in
                 ('search-v1/round4-soft/best.pt', 'offline-policy-v2/trajectory/best.pt')]
    for path, expected in pairs:
        if hashlib.sha256((ROOT/path).read_bytes()).hexdigest()!=expected:
            raise ValueError(f'Changed checkpoint {path}')
    return pairs


def locked_names():
    return [bridge_name(path) for path, _ in locked_models()]


def watch_model(folder,seed,count,audio):
    from trial import EpisodeStopped
    from experiment import save
    _,model=locked_names()
    bridge=Predictor()
    try:
        for s in range(seed,seed+count):
            result=run_player(folder,s,model,bridge,visible=True,audio=audio)
            save(ROOT/'captures'/f'watch-distilled-{s}.json',dict(result,model=model))
            print(result['score'],flush=True)
    except EpisodeStopped as stopped:
        print(stopped)
    finally:
        bridge.close()


def recover_record(names, first, count):
    """Preserve a completed episode if Windows briefly prevented an atomic rename."""
    target = OUT / 'native.json'
    staged = OUT / 'native.json.tmp'
    if not staged.is_file():
        return False
    rows = read(target) if target.exists() else []
    try:
        candidate = read(staged)
    except json.JSONDecodeError:
        return False
    if not isinstance(candidate, list) or len(candidate) != len(rows) + 1 or candidate[:-1] != rows:
        return False
    record = candidate[-1]
    if (record.get('model') not in names or record.get('seed') not in range(first, first + count)
            or not record.get('charged') or record.get('audio') != 'muted' or record.get('served', 0) <= 0
            or not record.get('bridge_ms')):
        return False
    if any((r['seed'], r['model']) == (record['seed'], record['model']) for r in rows):
        return False
    for attempt in range(10):
        try:
            staged.replace(target)
            print('Recovered a complete native result for seed', record['seed'], flush=True)
            return True
        except PermissionError:
            if attempt == 9:
                raise
            time.sleep(.25)
    return False


def evaluate():
    if os.name!='nt':
        raise RuntimeError('Run native validation in Windows')
    if read(OUT/'simulation-result.json')['comparison']['ci'][0]<=0:
        raise ValueError('Candidate did not meet the predeclared native evaluation criterion')
    seed,count=read(OUT/'protocol.json')['unity']
    names = locked_names()
    command = [sys.executable, '-u', str(ROOT / 'worker/token_native.py'), 'evaluate', *names,
               '--seed', str(seed), '--count', str(count), '--resume', '--charge-latency',
               '--output', '../offline-policy-v2/native']
    recover_record(names, seed, count)
    while True:
        result = subprocess.run(command, cwd=ROOT)
        if result.returncode == 0:
            return
        if not recover_record(names, seed, count):
            result.check_returncode()


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['evaluate'])
    p.parse_args()
    evaluate()
