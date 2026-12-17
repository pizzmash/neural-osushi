import subprocess
import time
from dataclasses import dataclass
import cv2
import numpy as np
from layout import GAME_X, GAME_Y, GAME_W, GAME_H, BARS, draw

cv2.setNumThreads(3)
W, H = 1920, 1080
SIZE = W * H * 3 // 2


def planes(data):
    return (data[:W * H].reshape(H, W), data[W * H:W * H * 5 // 4].reshape(H // 2, W // 2),
            data[W * H * 5 // 4:].reshape(H // 2, W // 2))


def ease(t):
    t = max(0., min(1., t))
    return t * t * (3. - 2. * t)


@dataclass(frozen=True)
class Timeline:
    first: int
    end: int

    def progress(self, n):
        if n < self.first + 52: return ease((n - self.first + 36) / 88)
        return 1. - ease((n - self.end - 61) / 88)


def rect(t):

    def even(v):
        return 2 * int(round(v / 2))

    return even(GAME_X * t), even(GAME_Y * t), even(W + (GAME_W - W) * t), even(H + (GAME_H - H) * t)


def pull(stream):
    b = stream.read(SIZE)
    if len(b) != SIZE: raise ValueError(f'Short input frame {len(b)}')
    return np.frombuffer(b, dtype=np.uint8)


def readproc(cmd):
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=4 * SIZE)


def render(video, output, work, seed, events, game_end, total):
    timeline = Timeline(events[0]['frame'], game_end)
    card_dir = work / 'cards'
    card_dir.mkdir()
    for i, e in enumerate([None] + events):
        draw(seed, len(events), e).save(card_dir / f'{i:03d}.png', compress_level=1)

    ff = ['ffmpeg', '-hide_banner', '-nostdin', '-loglevel', 'error']
    source = readproc(ff + [
        '-threads', '6', '-i',
        str(video), '-an', '-vf', 'fps=60,setsar=1', '-pix_fmt', 'yuv420p', '-threads', '1', '-f', 'rawvideo',
        '-'
    ])
    cards = readproc(ff + [
        '-framerate', '1', '-start_number', '0', '-i',
        str(card_dir /
            '%03d.png'), '-vf', 'scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p',
        '-threads', '1', '-f', 'rawvideo', '-'
    ])
    encoder = subprocess.Popen(ff + [
        '-y', '-f', 'rawvideo', '-pix_fmt', 'yuv420p', '-s', '1920x1080', '-r', '60', '-i', '-', '-i',
        str(video), '-map', '0:v', '-map', '1:a:0', '-c:v', 'h264_nvenc', '-preset', 'p5', '-tune', 'hq',
        '-rc', 'vbr', '-cq', '16', '-b:v', '0', '-profile:v', 'high', '-pix_fmt', 'yuv420p', '-colorspace',
        'bt709', '-color_trc', 'bt709', '-color_primaries', 'bt709', '-color_range', 'tv', '-c:a', 'copy',
        '-movflags', '+faststart',
        str(output)
    ],
                               stdin=subprocess.PIPE,
                               bufsize=4 * SIZE)
    start = time.monotonic()
    try:
        current = pull(cards.stdout)
        previous = current
        neutral = np.empty_like(current)
        for arr, val in zip(planes(neutral), [39, 133, 123]):
            arr[:] = val
        buffer = np.empty_like(current)
        output_planes = planes(buffer)
        j = 0
        change = -200
        for n in range(total):
            original = pull(source.stdout)
            t = timeline.progress(n)
            if t == 0:
                encoder.stdin.write(memoryview(original))
                continue
            if j < len(events) and n == events[j]['frame']:
                j += 1
                previous = current
                current = pull(cards.stdout)
                change = n
            x, y, w, h = rect(t)
            if t < 1:
                # Reveal chart and shelf gradually as the moving game uncovers the canvas.
                opacity = ease((t - .12) / .85)
                cv2.addWeighted(current, opacity, neutral, 1 - opacity, 0, dst=buffer.reshape(-1, 1))
            else:
                np.copyto(buffer, current)
            age = n - change
            if 0 <= age < 8 and j > 1:
                # Smooth just the changing bars; all text and percentages update on the decision frame.
                ramp = ease((age + 1) / 8)
                for k, (yp, old, new) in enumerate(zip(output_planes, planes(previous), planes(current))):
                    sub = 1 if k == 0 else 2
                    for bx, by, bw, bh in BARS:
                        top = by // sub
                        bottom = (by + bh + sub) // sub
                        left = bx // sub
                        right = (bx + bw + sub) // sub
                        roi = np.s_[top:bottom, left:right]
                        cv2.addWeighted(new[roi], ramp, old[roi], 1 - ramp, 0, dst=yp[roi])
            for k, (yp, src) in enumerate(zip(output_planes, planes(original))):
                sub = 1 if k == 0 else 2
                sw, sh = w // sub, h // sub
                left, top = x // sub, y // sub
                dest = yp[top:top + sh, left:left + sw]
                cv2.resize(src, (sw, sh), dst=dest, interpolation=cv2.INTER_AREA)
            encoder.stdin.write(memoryview(buffer))
            if n % 2400 == 0:
                print('frame', n, 'of', total, 'wall', round(time.monotonic() - start, 1), flush=True)
        if j != len(events) or source.stdout.read(1) or cards.stdout.read(1):
            raise ValueError('Video and decision stream lengths disagree')
        encoder.stdin.close()
        if encoder.wait() or source.wait() or cards.wait(): raise RuntimeError('media tool failed')
    finally:
        for p in (source, cards, encoder):
            if p.poll() is None:
                p.kill()
                p.wait()
    print('rendered', total, 'frames in', round(time.monotonic() - start, 1), 's', flush=True)
