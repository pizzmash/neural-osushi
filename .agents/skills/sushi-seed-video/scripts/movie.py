"""Recover frame-accurate decision overlays from one self-contained recording directory."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'worker'))
from token_policy import Policy
from token_rollout import BASE
from token_state import ObservationHistory, pack, player_state
from render import render
from verify import verify


def check():
    from layout import font
    font(24, 'b')
    for tool in ('ffmpeg', 'ffprobe'):
        if not shutil.which(tool): raise RuntimeError(f'Missing {tool}')
    subprocess.run([
        'ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'color=s=192x108:d=0.1', '-c:v', 'h264_nvenc', '-f',
        'null', '-'
    ],
                   check=True)
    print('Video tools ready', flush=True)


def recover_clock(movie, first_wall, end_wall):
    cmd = [
        'ffmpeg', '-v', 'error', '-i',
        str(movie), '-an', '-vf', 'fps=60,crop=148:54:78:50,scale=74:27,format=gray', '-threads', '1', '-f',
        'rawvideo', '-'
    ]
    pixels = np.frombuffer(subprocess.check_output(cmd), np.uint8).reshape(-1, 27, 74) < 75
    changes = np.count_nonzero(pixels[1:] != pixels[:-1], axis=(1, 2))
    edges = np.flatnonzero(changes > 13) + 1
    # The timer shows 3:00 before play; each of its next 180 visible changes is a second boundary.
    period = (end_wall - first_wall) / 180 * 60
    for i in np.flatnonzero(abs(edges - (first_wall * 60 + period)) < 48):
        seq = edges[i:i + 180]
        if len(seq) == 180 and max(abs(np.diff(seq) - period)) < 12 and abs(seq[-1] - end_wall * 60) < 48:
            origin = int(seq[0] - round(np.median(np.diff(seq))))
            return np.r_[origin, seq], len(pixels)
    raise ValueError(
        'Could not align 180 clock changes to this recording. Inspect raw video and capture timing.')


def records(run, meta):
    rows = [json.loads(line) for line in (run / 'decisions.jsonl').read_text().splitlines()]
    if not rows or len(rows) != meta['decisions']: raise ValueError('Incomplete player journal')
    if meta['source'] == 'reference':
        lines = (run / 'reference.log').read_text(encoding='utf8', errors='replace').splitlines()
        reference = [line[12:].split('|') for line in lines if line.startswith('SUSHI event ')]
        if len(reference) != len(rows): raise ValueError('Reference and replay decision counts differ')
    board = plate = -1
    for i, row in enumerate(rows):
        b, p, obs, ids, features = row['packet'].split('|')
        visible_ms = int(obs.split(',', 1)[0])
        if meta['source'] == 'reference':
            selected, ids, obs, features = reference[i]
            if int(selected) != row['action']: raise ValueError('Reference action differs from the recording')
            # TokenDecision sends board/target for cutting-board choices only.
            b, p = (board, plate) if ids.split(',')[0] == '32' else (-1, -1)
            features = features.replace(';', ',')
        options = list(map(int, ids.split(',')))
        state = np.fromstring(obs, sep=',', dtype=np.int32)
        features = np.fromstring(features, sep=',', dtype=np.float32).reshape(len(options), 44)
        yield row, int(b), int(p), state, options, features, visible_ms
        a = row['action']
        if a < 28: board, plate = divmod(a, 4)
        elif a < 31: board, plate = a - 28, -1


def make_events(run, meta, clock):
    weights = ROOT / meta['model']
    if hashlib.sha256(weights.read_bytes()).hexdigest() != meta['sha256']:
        raise ValueError('Model checksum differs')
    ck = torch.load(weights, map_location='cpu', weights_only=False)
    model = Policy(ck['arch'], np.loadtxt(BASE, delimiter=','))
    model.load_state_dict(ck['state'])
    model.eval()
    hist = ObservationHistory()
    events = []
    for row, board, plate, obs, options, features, visible_ms in records(run, meta):
        state = player_state(obs, board, plate, hist, ck['forecast'])
        x, a = pack(features, options)
        with torch.inference_mode():
            z, _ = model(*(torch.from_numpy(v[None]) for v in (state, x, a)))
            probs = torch.softmax(z[0, :len(options)], 0).tolist()
        if options[np.argmax(probs)] != row['action']:
            raise ValueError(f'Model/action mismatch at decision {len(events)+1}')
        frame = round(float(np.interp(180 - visible_ms / 1000, np.arange(181), clock)))
        if abs(frame / 60 - row['wall']) > .80 or (events and frame <= events[-1]['frame']):
            raise ValueError('HUD sync disagrees with live decision timestamps')
        events.append(
            dict(index=len(events) + 1,
                 frame=frame,
                 chosen=row['action'],
                 board=board,
                 options=options,
                 probs=probs,
                 rice=int(obs[8]),
                 nori=int(obs[10]),
                 rice_refill=bool(obs[9]),
                 nori_refill=bool(obs[11]),
                 fillets=[int(sum(obs[32:42] == f)) for f in range(3)]))
    return events


def render_job(run):
    meta = json.loads((run / 'capture.json').read_text())
    if 'score' not in meta or 'end_wall' not in meta or not (run / 'game.mkv').is_file():
        raise ValueError(f'Incomplete capture in {run}; inspect player.log and the spool path in capture.json')
    seed, score = meta['seed'], meta['score']
    source = run / 'game.mkv'
    stem = f'seed-{seed}-{score}'
    first = json.loads(next(iter((run / 'decisions.jsonl').read_text().splitlines())))
    clock, total = recover_clock(source, first['wall'], meta['end_wall'])
    events = make_events(run, meta, clock)
    with tempfile.TemporaryDirectory(prefix='.edit-', dir=run) as tmp:
        work = Path(tmp)
        overlay = work / (stem + '-ai.mp4')
        plain = work / (stem + '-game.mp4')
        subprocess.run([
            'ffmpeg', '-v', 'error', '-i',
            str(source), '-map', '0:v:0', '-map', '0:a:0', '-c', 'copy', '-movflags', '+faststart',
            str(plain)
        ],
                       check=True)
        render(source, overlay, work, seed, events, int(clock[-1]), total)
        verify(overlay, source, work, events, int(clock[-1]), total)
        (work / 'overlay.json').write_text(
            json.dumps(dict(seed=seed, source=meta['source'], events=events), ensure_ascii=False))
        for path in (plain, overlay, work / 'result.jpg', work / 'overlay.json', work / 'verified.json'):
            os.replace(path, run / path.name)
    print('Finished:', run / overlay.name, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true')
    p.add_argument('run', type=Path, nargs='?')
    args = p.parse_args()
    if not args.check and not args.run: p.error('provide a recording directory or --check')
    check()
    if args.run:
        torch.set_num_threads(1)
        render_job(args.run.resolve())
