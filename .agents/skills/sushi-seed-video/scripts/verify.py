import json, re, subprocess
import numpy as np, cv2
from PIL import Image
from render import rect, Timeline


def run(*args):
    return subprocess.check_output(list(map(str, args)))


def audio_sha(file):
    return run('ffmpeg', '-nostdin', '-loglevel', 'error', '-i', file, '-map', '0:a', '-c', 'copy', '-f',
               'hash', '-')


def lowread(file, flt):
    return subprocess.Popen([
        'ffmpeg', '-nostdin', '-loglevel', 'error', '-threads', '5', '-i',
        str(file), '-vf', flt, '-an', '-pix_fmt', 'gray', '-threads', '1', '-f', 'rawvideo', '-'
    ],
                            stdout=subprocess.PIPE)


def verify_viewport(source, output, timeline, total):
    filt = 'fps=60,scale=240:135:flags=area,format=gray'
    player = lowread(source, filt)
    edit = lowread(output, filt)
    maps = {}
    roi = np.s_[8:-8, 8:-8]
    metrics = []
    for n in range(total):
        a = np.frombuffer(player.stdout.read(240 * 135), np.uint8).reshape(135, 240)
        b = np.frombuffer(edit.stdout.read(240 * 135), np.uint8).reshape(135, 240)
        t = timeline.progress(n)
        x, y, w, h = rect(t)
        if (x, y, w, h) not in maps:
            gx, gy = np.meshgrid(np.arange(240, dtype='f'), np.arange(135, dtype='f'))
            # Project every source sample to its expected screen position in the actual encoded movie.
            maps[(x, y, w, h)] = (((gx + .5) * w / 1920 + x / 8 - .5).astype('f'),
                                  ((gy + .5) * h / 1080 + y / 8 - .5).astype('f'))
        small = cv2.remap(b, *maps[(x, y, w, h)], cv2.INTER_LINEAR)
        ref = cv2.GaussianBlur(a, (5, 5), 1.1)[roi]
        got = cv2.GaussianBlur(small, (5, 5), 1.1)[roi]
        correct = cv2.absdiff(ref, got).mean()
        full_error = cv2.absdiff(a, b).mean()
        metrics.append((float(correct), float(full_error)))
    if player.stdout.read(1) or edit.stdout.read(1) or player.wait() or edit.wait():
        raise ValueError('Frame count or decoder mismatch')
    m = np.array(metrics)
    steady = m[timeline.first + 52:timeline.end + 61]
    print('game window error, worst',
          m[:, 0].max(),
          'steady range',
          steady[:, 0].min(),
          steady[:, 0].max(),
          'min distance to full',
          steady[:, 1].min(),
          flush=True)
    if np.max(m[:, 0]) >= 7 or np.min(steady[:, 1]) <= 19:
        raise ValueError('Composited viewport differs from recorded gameplay')
    return {
        'frames': len(m),
        'steady': len(steady),
        'max_game_region_error': float(m[:, 0].max()),
        'full_frame_intrusions': int(sum(steady[:, 1] < 19))
    }


def verify_choices(output, work, events, timeline):
    # Check all steady-state frames against a known counter glyph for each decision.
    x, y, w, h = 1756, 122, 126, 34
    rd = lowread(output, f'crop={w}:{h}:{x}:{y},format=gray')
    raw = rd.stdout.read()
    if rd.wait(): raise RuntimeError('Could not decode counters')
    frames = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    templates = []
    for e in events:
        with Image.open(work / 'cards' / f"{e['index']:03d}.png") as im:
            templates.append(np.array(im.crop((x, y, x + w, y + h)).convert('L')) > 101)
    template = np.stack(templates).reshape(len(templates), -1)
    ids = np.array([e['frame'] for e in events])
    # Use binary glyphs with a few reference masks per digit group. Classify unique glyph bitmaps once.
    first, last = timeline.first + 52, timeline.end + 61
    glyphs = (frames[first:last] > 101).reshape(last - first, -1)
    packed = np.packbits(glyphs, axis=1)
    unique, inv = np.unique(packed, axis=0, return_inverse=True)
    classes = []
    for item in unique:
        bits = np.unpackbits(item)[:h * w]
        errors = np.count_nonzero(template != bits[None, :], axis=1)
        classes.append(int(errors.argmin()))
    seen = np.asarray(classes)[inv]
    expect = np.searchsorted(ids, np.arange(first, last), side='right') - 1
    wrong = np.flatnonzero(seen != expect)
    print('decision IDs across steady frames',
          len(set(seen)),
          'mismatches',
          len(wrong),
          wrong[:8],
          flush=True)
    if len(wrong): raise ValueError(f'Incorrect decision graphic at frame {first+wrong[0]}')
    return len(seen)


def verify(output, source, work, events, game_end, total):
    info = json.loads(run('ffprobe', '-v', 'error', '-show_format', '-show_streams', '-of', 'json', output))
    v, a = info['streams']
    if (v['codec_name'], v['width'], v['height'], v['avg_frame_rate'],
            int(v['nb_frames'])) != ('h264', 1920, 1080, '60/1', total):
        raise ValueError('Output format or duration mismatch')
    if a['codec_name'] != 'aac' or a['channels'] != 2 or audio_sha(output) != audio_sha(source):
        raise ValueError('Game audio stream changed or is missing')
    loudness = subprocess.run(
        ['ffmpeg', '-nostdin', '-i',
         str(output), '-vn', '-af', 'volumedetect', '-f', 'null', '-'],
        stderr=subprocess.PIPE,
        text=True,
        check=True).stderr
    peak = re.search(r'max_volume: ([-.\d]+) dB', loudness)
    if not peak or float(peak[1]) < -80: raise ValueError('Recorded game audio is silent')
    timeline = Timeline(events[0]['frame'], game_end)
    report = verify_viewport(source, output, timeline, total)
    report['counter_frames'] = verify_choices(output, work, events, timeline)
    report.update(duration_s=float(info['format']['duration']), audio_peak_db=float(peak[1]))
    (work / 'verified.json').write_text(json.dumps(report, indent=2))
    run('ffmpeg', '-v', 'error', '-nostdin', '-sseof', '-1', '-i', output, '-frames:v', '1', '-vf',
        'scale=960:540', work / 'result.jpg')
