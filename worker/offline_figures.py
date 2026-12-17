"""Plot development curves and the untouched score distributions from saved records."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path(__file__).resolve().parents[1]/'results/offline-policy-v2'
font=Path('/mnt/c/Windows/Fonts/meiryo.ttc')
if font.exists():
    font_manager.fontManager.addfont(str(font))
    plt.rcParams['font.family']=font_manager.FontProperties(fname=str(font)).get_name()
plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False})


def read(path):return json.loads(path.read_text())


def plot_learning():
    fig,(left,right)=plt.subplots(1,2,figsize=(11.1,4.9),layout='constrained')
    for ax,items in [(left,[('focus','重要局面の重点学習'),('crossfit','将来注文を分割して採点'),('gap','得点差をロジットに回帰')]),
                     (right,[('residual','候補特徴で補正'),('trajectory','実行した行動も使用'),('iteration','終盤の再採点で追加学習'),
                             ('q-archive','Q推定・既存データ'),('q-refreshed','Q推定・終盤を追加')])]:
        for name,label in items:
            rows=read(OUT/name/'curve.json')['curve']
            if name.startswith('q-'):rows=[r for r in rows if r['horizon']==32.]
            ax.plot([r['step'] for r in rows],[r['paired']['mean'] for r in rows],marker='o',ms=3,lw=1.6,label=label)
        ax.axhline(0,ls='--',lw=.8,color='#657380');ax.grid(axis='y',alpha=.22)
        ax.set_xlabel('勾配更新回数');ax.legend(frameon=False,fontsize=8)
    left.set_ylabel('round4-soft との平均点差');left.set_title('既存入力での3手法');right.set_title('行動候補の特徴を加えた手法')
    fig.suptitle('探索なしの方策学習　｜　共通の開発用768シード')
    fig.savefig(OUT/'learning.png',dpi=160);plt.close(fig)


def plot_scores():
    report = read(OUT / 'results.json')
    selected = report['selection']['winner']['name']
    arms = [('独立環境', read(OUT / 'final/baseline.json')['rows'],
             read(OUT / 'final' / f'{selected}.json')['rows'])]
    if report['native']:
        raw = read(OUT / 'native.json')
        old = [r for r in raw if r['model'].endswith('round4-soft/best.pt')]
        new = [r for r in raw if r['model'].endswith(f'{selected}/best.pt')]
        arms.append(('高速ヘッドレス実機', old, new))

    fig, axes = plt.subplots(2, len(arms), figsize=(5.6 * len(arms), 6.8),
                             sharey='row', squeeze=False, layout='constrained')
    bins = [-np.inf, -140.5, -70.5, -.5, .5, 70.5, 140.5, np.inf]
    labels = ['≤−141', '−140\n〜−71', '−70\n〜−1', '同点', '+1\n〜+70', '+71\n〜+140', '≥+141']
    colors = ['#b66350'] * 3 + ['#98a2a9'] + ['#087e87'] * 3
    for column, (label, baseline, new) in enumerate(arms):
        upper, lower = axes[:, column]
        for rows, title, color in ((baseline, 'round4-soft', '#677581'), (new, 'trajectory', '#087e87')):
            points, counts = np.unique([r['score'] for r in rows], return_counts=True)
            upper.step(points, counts.cumsum() / counts.sum(), where='post', lw=2, label=title, color=color)
        upper.axvline(8000, ls=':', lw=1, color='#667784')
        upper.grid(axis='y', alpha=.22)
        upper.legend(frameon=False, fontsize=9)
        upper.set_title(f'{label}　｜　共通{len(baseline):,}シード')
        upper.set_xlabel('得点')

        reference = {r['seed']: r['score'] for r in baseline}
        differences = [r['score'] - reference[r['seed']] for r in new]
        shares = np.histogram(differences, bins=bins)[0] / len(differences)
        bars = lower.bar(range(len(labels)), shares, width=.76, color=colors)
        lower.set_xticks(range(len(labels)), labels, fontsize=9)
        lower.bar_label(bars, labels=[f'{v:.1%}' for v in shares], fontsize=8, padding=2)
        lower.margins(y=.19)
        lower.set_xlabel('同一シードでの得点差（trajectory − round4-soft）')
    axes[0, 0].set_ylabel('その点数以下の試合の割合')
    axes[1, 0].set_ylabel('試合の割合')
    fig.suptitle('未使用シードでの得点分布と対戦ごとの点差')
    fig.savefig(OUT / 'distribution.png', dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    plot_learning()
    plot_scores()
