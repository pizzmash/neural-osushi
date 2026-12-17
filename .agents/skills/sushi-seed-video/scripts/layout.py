from functools import lru_cache
from pathlib import Path
import os
from PIL import Image, ImageDraw, ImageFont

GAME_X, GAME_Y, GAME_W, GAME_H = 24, 82, 1440, 810
FISH = ['マグロ', 'サーモン', 'イカ', 'ウニ', 'イクラ', 'エビ', 'イワシ']
BG = '#111C24'
SOFT = '#B7C8CC'
LIGHT = '#F6F7EF'
GOLD = '#FFD28A'
TEAL = '#80D2C4'
RULE = '#334651'
TRACK = '#394C55'
SELECT = '#253337'
AMBER_TRACK = '#4A514A'
LX, RX = 1495, 1894
# Bars use a fixed track at each rank. Only the fill changes between decisions.
BARS = [(LX + 18, 267, RX - LX - 36, 9), (LX + 11, 425, RX - LX - 22, 7), (LX + 11, 559, RX - LX - 22, 7),
        (LX + 11, 693, RX - LX - 22, 7)]


@lru_cache(None)
def font(sz, mode):
    return ImageFont.truetype(str(
        Path(os.environ.get('SUSHI_VIDEO_FONTS', '/mnt/c/Windows/Fonts')) / {
            'r': 'YuGothM.ttc',
            'b': 'YuGothB.ttc',
            'n': 'segoeuib.ttf',
            's': 'segoeui.ttf'
        }[mode]),
                              sz,
                              index=0)


def text(d, x, y, words, size, fill=LIGHT, mode='r', anchor='lm'):
    d.text((x, y), words, font=font(size, mode), fill=fill, anchor=anchor)


def segment(d, x, y, x2, y2, fill=RULE):
    d.line((x, y, x2, y2), fill=fill, width=2)


def action(a, board):
    if a < 28: return f'{FISH[a//4]}を{a%4+1}番皿へ'
    if a < 31: return FISH[a - 28] + 'を先に切る'
    if a == 31: return '少し待つ'
    if a == 32: return 'まな板を離れる'
    return FISH[board] + 'をもう1枚切る'


def percent(z):
    if 0 < z < 0.0005: return '<0.1%'
    if 0.9995 <= z < 1: return '>99.9%'
    return f'{100*z:.1f}%'


def choices(e):
    return sorted(zip(e['options'], e['probs']), key=lambda q: -q[1])


def draw(seed, count, e=None):
    frame = Image.new('RGB', (1920, 1080), BG)
    d = ImageDraw.Draw(frame)
    text(d, 24, 40, 'にぎって！お寿司', 34, LIGHT, 'b')
    segment(d, 315, 25, 315, 55)
    text(d, 335, 40, 'スコアアタック', 25, SOFT)
    text(d, 1462, 41, f'シード  {seed}', 22, SOFT, 'r', 'rm')
    text(d, LX + 2, 42, 'AIの行動確率', 37, LIGHT, 'b')
    segment(d, LX, 82, RX, 82)
    # Clear margins around the embedded game; no HUD is covered.
    d.rounded_rectangle((LX, 104, RX, 298), radius=16, fill=SELECT)
    d.rounded_rectangle((LX + 17, 125, LX + 25, 153), radius=4, fill=GOLD)
    text(d, LX + 40, 139, '選んだ行動', 23, GOLD, 'b')
    if e:
        text(d, RX - 17, 139, f"{e['index']} / {count}", 21, SOFT, 's', 'rm')
        opt = choices(e)
        a, p = opt[0]
        text(d, LX + 18, 190, action(a, e['board']), 34, LIGHT, 'b')
        text(d, RX - 19, 230, percent(p), 33, GOLD, 'n', 'rm')
    else:
        opt = []
    text(d, LX + 9, 335, 'ほかの候補', 24, SOFT, 'b')
    for j in range(1, 4):
        y = 382 + (j - 1) * 134
        if j < len(opt):
            a, p = opt[j]
            text(d, LX + 10, y, action(a, e['board']), 27, LIGHT, 'b')
            text(d, RX - 9, y + 1, percent(p), 25, SOFT, 'n', 'rm')
        segment(d, LX + 9, y + 78, RX - 8, y + 78)
    if len(opt) > 4:
        text(d, LX + 10, 801, f'残り{len(opt)-4}候補の合計', 22, SOFT)
        text(d, RX - 9, 801, percent(sum(p for _, p in opt[4:])), 24, SOFT, 's', 'rm')
    for j, (x, y, w, h) in enumerate(BARS):
        if j == 0 or len(opt) > j:
            d.rounded_rectangle((x, y, x + w, y + h), radius=h // 2, fill=AMBER_TRACK if j == 0 else TRACK)
            if len(opt) > j:
                fill = round(w * opt[j][1])
                if fill > 0:
                    d.rounded_rectangle((x, y, x + fill, y + h),
                                        radius=min(h // 2, fill // 2),
                                        fill=GOLD if j == 0 else TEAL)
    # Leave the same typographic baseline in place for the whole run.
    segment(d, 24, 914, 1894, 914)
    text(d, 27, 944, '判断時の在庫', 23, TEAL, 'b')
    text(d, 741, 944, '仕込み済みの切り身', 23, TEAL, 'b')
    segment(d, 706, 939, 706, 1034)
    positions = [28, 365, 741, 1130, 1510]
    labels = ['シャリ', '海苔', 'マグロ', 'サーモン', 'イカ']
    values = []
    if e:
        values = [('補充中' if e['rice_refill'] else f"{e['rice']}貫分", e['rice_refill']),
                  ('補充中' if e['nori_refill'] else f"{e['nori']}枚", e['nori_refill'])
                  ] + [(f'{v}枚', False) for v in e['fillets']]
    for j, (x, lab) in enumerate(zip(positions, labels)):
        text(d, x, 999, lab, 27, SOFT)
        if e:
            val, re = values[j]
            text(d, x + (113 if j == 0 else 133), 999, val, 31, GOLD if re else LIGHT, 'b')
    return frame
