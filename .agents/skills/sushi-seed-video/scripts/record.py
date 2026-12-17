"""Capture a seeded match on Windows, then run the video editor in the repository's WSL distro."""
import argparse
from contextlib import contextmanager, ExitStack
import ctypes
from ctypes import wintypes
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parents[3]
sys.path.insert(0, str(ROOT / 'worker'))


def wsl(*args):
    from wsl_runtime import wsl_python
    editor = (SCRIPTS / 'movie.py').relative_to(ROOT).as_posix()
    subprocess.run(wsl_python(editor, *args), check=True)


@contextmanager
def exclusive_capture():
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateMutexW.argtypes = (ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR)
    kernel.CreateMutexW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = (wintypes.HANDLE, )
    handle = kernel.CreateMutexW(None, False, 'Local\\NeuralOsushiVideoCapture')
    if not handle:
        raise ctypes.WinError(ctypes.get_last_error())
    busy = ctypes.get_last_error() == 183
    try:
        if busy:
            raise RuntimeError('Another seed recording is running')
        processes = subprocess.check_output(
            ['tasklist', '/FI', 'IMAGENAME eq Make_it_Sushi.exe', '/FO', 'CSV', '/NH'])
        if b'make_it_sushi.exe' in processes.lower():
            raise RuntimeError(
                'A game window is already open; OBS must be able to identify the recording window')
        yield
    finally:
        kernel.CloseHandle(handle)


def close_game(proc):
    if proc.poll() is not None:
        return
    win = ctypes.WinDLL('user32')
    win.GetWindowThreadProcessId.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
    win.PostMessageW.argtypes = (wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM)

    @ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    def close(hwnd, unused):
        pid = wintypes.DWORD()
        win.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == proc.pid:
            win.PostMessageW(hwnd, 0x10, 0, 0)
        return True

    win.EnumWindows(close, 0)
    try:
        proc.wait(5)
    except subprocess.TimeoutExpired:
        proc.terminate()
        proc.wait(10)


class Journal:
    """Store the exact observation and candidate rows used by the player bridge."""

    def __init__(self, runner, file, tape):
        self.runner, self.file, self.tape = runner, file, tape
        self.count = 0
        self.start = None

    def request(self, episode, name, packet, timed=False):
        if packet in ('prepare', 'close'):
            return self.runner.request(episode, name, packet) if self.runner else 'ready'
        if self.tape is None:
            action, latency = self.runner.request(episode, name, packet, timed=True)
        else:
            if self.count >= len(self.tape):
                raise ValueError('Replay exceeded the reference decisions')
            action, latency = str(self.tape[self.count]), 0.
        if action not in packet.split('|')[3].split(','):
            raise ValueError(f'Reference action is unavailable at decision {self.count+1}')
        self.file.write(
            json.dumps(dict(packet=packet, action=int(action), wall=time.monotonic() - self.start)) + '\n')
        self.file.flush()
        self.count += 1
        return action, latency


def capture(seed, reference, run):
    from offline_player import bridge_name, locked_models
    from recorder import recorder
    from strategy_experiment import PERIOD_MS, controller_settings
    from token_native import Predictor, connection
    from token_rollout import BASE
    from watch import working_player

    folder = working_player(verify_source=True)
    model, sha256 = locked_models()[1]
    name = bridge_name(model)
    tape = None
    if reference:
        ref = reference.read_text(encoding='utf8', errors='replace')
        if not re.search(rf'^SUSHI result seed={seed} fish=0 ', ref, re.M):
            raise ValueError('Reference log is from a different seed or mode')
        tape = [int(s[12:].split('|')[0]) for s in ref.splitlines() if s.startswith('SUSHI event ')]
        if not tape: raise ValueError('Reference does not contain decision events')
        shutil.copyfile(reference, run / 'reference.log')
    env = {k: v for k, v in os.environ.items() if not k.startswith('SUSHI_')}
    env.update(controller_settings(), SUSHI_EXPLORE='0', SUSHI_PERIOD_MS=str(PERIOD_MS))
    env.update(SUSHI_SEED=str(seed),
               SUSHI_FISH='0',
               SUSHI_CLOCK='paired',
               SUSHI_EVENTS='1',
               SUSHI_AUTOCLOSE='0',
               SUSHI_MUTE='0',
               SUSHI_STRATEGY_INPUTS='stock',
               SUSHI_STRATEGY_MODEL=str(BASE.resolve()))
    spool = Path(tempfile.mkdtemp(prefix='sushi-video-media-'))
    meta = dict(seed=seed,
                model=model,
                sha256=sha256,
                spool=str(spool),
                source='reference' if tape else 'live')
    manifest = run / 'capture.json'
    manifest.write_text(json.dumps(meta, indent=2), encoding='utf8')
    # Unity canonicalizes UNC logFile paths incorrectly. Use a native file during play.
    log = spool / 'player.log'
    with ExitStack() as cleanup, recorder(spool) as obs, (run / 'decisions.jsonl').open(
            'w', encoding='utf8') as stream:
        predictor = Predictor() if tape is None else None
        journal = Journal(predictor, stream, tape)
        try:
            journal.request('init', name, 'prepare')
            with connection(journal, name) as (cfg, actions, _, episode):
                env.update(cfg)
                proc = None
                obs('start')
                try:
                    journal.start = time.monotonic()
                    proc = subprocess.Popen([
                        str(folder / 'Make_it_Sushi.exe'), '-logFile',
                        str(log), '-screen-fullscreen', '1', '-window-mode', 'borderless', '-screen-width',
                        '1920', '-screen-height', '1080'
                    ],
                                            cwd=folder,
                                            env=env)
                    ended = None
                    while ended is None or time.monotonic() - ended < 17:
                        elapsed = time.monotonic() - journal.start
                        if elapsed > 270 or proc.poll() is not None:
                            raise RuntimeError('Game closed early or timed out')
                        if ended is None and log.exists():
                            contents = log.read_text(encoding='utf8', errors='replace')
                            if re.search(rf'^SUSHI result seed={seed} fish=0 ', contents, re.M):
                                ended = time.monotonic()
                        time.sleep(.25)
                    meta['end_wall'] = ended - journal.start
                    status = obs('status')
                    if not status['record']['outputActive'] or (status['width'], status['height']) != (1920,
                                                                                                       1080):
                        raise RuntimeError(f'Window capture failed: {status}')
                finally:
                    try:
                        output = Path(obs('stop')['outputPath'])
                        cleanup.callback(shutil.move, str(output), str(run / 'game.mkv'))
                    finally:
                        if proc: close_game(proc)
                if not actions or (tape and actions != tape): raise ValueError('Incomplete decision sequence')
        finally:
            if predictor: predictor.close()
    log = Path(shutil.move(str(log), str(run / 'player.log')))
    content = log.read_text(encoding='utf8', errors='replace')
    scores = re.findall(r'^SetRankingData\s*:\s*(\d+)\s*:', content, re.M)
    if not scores or len(set(scores)) != 1:
        raise ValueError('Result screen score missing or ambiguous; inspect game.mkv')
    meta.update(score=int(scores[-1]), decisions=journal.count)
    meta.pop('spool')
    manifest.write_text(json.dumps(meta, indent=2), encoding='utf8')
    if not any(spool.iterdir()): spool.rmdir()
    print('Result screen score:', meta['score'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--seed', type=int)
    choice.add_argument('--finish', type=Path, help='Render a completed recording again')
    p.add_argument('--replay-log', type=Path, help='Replay a specific logged action sequence')
    p.add_argument('--capture-only', action='store_true')
    a = p.parse_args()
    if a.finish:
        if a.replay_log or a.capture_only: p.error('--finish only takes a completed run directory')
        run = (ROOT / a.finish).resolve()
    else:
        if not -(2**31) <= a.seed < 2**31: p.error('seed must be a signed 32-bit integer')
        with exclusive_capture():
            wsl('--check')
            tag = f'{a.seed}-{datetime.now():%Y%m%d-%H%M%S}-{uuid4().hex[:6]}'
            run = ROOT / 'captures/seed-videos' / tag
            run.mkdir(parents=True, exist_ok=False)
            print('Recording directory:', run, flush=True)
            capture(a.seed, (ROOT / a.replay_log).resolve() if a.replay_log else None, run)
    if not a.capture_only:
        wsl(run.relative_to(ROOT).as_posix())


if __name__ == '__main__': main()
