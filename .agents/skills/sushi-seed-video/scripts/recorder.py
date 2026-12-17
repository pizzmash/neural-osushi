"""Isolated OBS profile with game-window and per-process audio capture on Windows."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import secrets
import shutil
import socket
import subprocess
import tempfile
import time


def profile(root, media):
    config = root / 'obs/config/obs-studio'
    profile_dir = config / 'basic/profiles/SushiCapture'
    scenes = config / 'basic/scenes'
    profile_dir.mkdir(parents=True)
    scenes.mkdir(parents=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    password = secrets.token_urlsafe(32)
    control_file = root / 'control.json'
    control_file.write_text(json.dumps(dict(port=port, password=password)))
    (config / 'global.ini').write_text(f'''[General]
FirstRun=true
Pre19Defaults=false
Pre21Defaults=false
Pre23Defaults=false
LastVersion=486539266
EnableAutoUpdates=false
Language=en-US
[Basic]
Profile=SushiCapture
ProfileDir=SushiCapture
SceneCollection=SushiCapture
SceneCollectionFile=SushiCapture
[BasicWindow]
PreviewEnabled=false
SysTrayEnabled=true
SysTrayWhenStarted=true
EnableAutoRemux=false
[OBSWebSocket]
FirstLoad=false
ServerEnabled=true
ServerPort={port}
AuthRequired=true
ServerPassword={password}
AlertsEnabled=false
''',
                                       encoding='utf8')
    (profile_dir / 'basic.ini').write_text(f'''[General]
Name=SushiCapture
[Output]
Mode=Simple
[SimpleOutput]
FilePath={media.as_posix()}
RecFormat=mkv
RecQuality=HQ
RecEncoder=nvenc
ABitrate=192
RecTracks=1
[Video]
BaseCX=1920
BaseCY=1080
OutputCX=1920
OutputCY=1080
FPSType=0
FPSCommon=60
ColorFormat=NV12
ColorSpace=709
ColorRange=Partial
[Audio]
SampleRate=48000
ChannelSetup=Stereo
''',
                                           encoding='utf8')
    scene = dict(name='Game', id='scene', versioned_id='scene', settings={'items': []})
    (scenes / 'SushiCapture.json').write_text(
        json.dumps(
            dict(name='SushiCapture',
                 current_scene='Game',
                 current_program_scene='Game',
                 scene_order=[{
                     'name': 'Game'
                 }],
                 sources=[scene],
                 groups=[],
                 transitions=[],
                 current_transition='Fade',
                 modules={})))
    return control_file


@contextmanager
def recorder(media):
    install = Path(os.getenv('SUSHI_OBS_DIR', Path(os.environ['ProgramFiles']) / 'obs-studio'))
    node = shutil.which('node')
    if not node or not (install / 'bin/64bit/obs64.exe').is_file():
        raise RuntimeError('Windows OBS Studio and Node 22+ are required')
    with tempfile.TemporaryDirectory(prefix='sushi-video-obs-') as session:
        root = Path(session)
        shutil.copytree(install, root / 'obs', ignore=shutil.ignore_patterns('config', 'logs', 'crashes'))
        control_file = profile(root, media)

        def call(command):
            return json.loads(
                subprocess.check_output(
                    [node, str(Path(__file__).with_name('obs.cjs')),
                     str(control_file), command],
                    stderr=subprocess.PIPE,
                    timeout=20))

        exe = root / 'obs/bin/64bit/obs64.exe'
        proc = subprocess.Popen([
            str(exe), '--portable', '--multi', '--disable-updater', '--disable-shutdown-check',
            '--minimize-to-tray', '--profile', 'SushiCapture', '--collection', 'SushiCapture'
        ],
                                cwd=exe.parent,
                                creationflags=subprocess.CREATE_NO_WINDOW)
        try:
            deadline = time.monotonic() + 45
            while True:
                try:
                    call('ready')
                    break
                except subprocess.CalledProcessError as exc:
                    if proc.poll() is not None or time.monotonic() >= deadline:
                        raise RuntimeError(exc.stderr.decode(errors='replace')) from exc
                    time.sleep(.5)
            mode = call('setup')
            if (mode['outputWidth'], mode['outputHeight'], mode['fpsNumerator'],
                    mode['fpsDenominator']) != (1920, 1080, 60, 1):
                raise RuntimeError(f'Unexpected recording mode {mode}')
            yield call
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)
