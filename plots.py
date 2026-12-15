"""Report figures from one or more run folders: training reward / sampled accuracy and validation accuracy.
Usage: python plots.py runs/grpo runs/grpo_starter_reward ... --out figures"""
import argparse, json
from pathlib import Path
import matplotlib.pyplot as plt


def smooth(y, k=5):
    return [sum(y[max(0, i - k + 1):i + 1]) / len(y[max(0, i - k + 1):i + 1]) for i in range(len(y))]


def main():
    p = argparse.ArgumentParser(); p.add_argument('runs', nargs='+', type=Path); p.add_argument('--out', type=Path, default=Path('figures'))
    a = p.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for run in a.runs:
        h = [r for r in json.loads((run / 'history.json').read_text()) if 'reward' in r]
        steps = [r['step'] for r in h]
        ax[0].plot(steps, smooth([r['reward'] for r in h]), label=run.name)
        acc = [r.get('rewards/correct_reward/mean') for r in h]
        if all(v is not None for v in acc):
            ax[1].plot(steps, smooth(acc), label=run.name)
        vc = run / 'val_curve.json'
        if vc.exists():
            v = json.loads(vc.read_text())
            ax[2].plot([r['step'] for r in v], [r['all'] for r in v], marker='o', label=run.name)
    for x, t in zip(ax, ['Mean training reward (smoothed)', 'Sampled training accuracy (smoothed)',
                         'Greedy validation accuracy']):
        x.set_title(t); x.set_xlabel('Optimizer step'); x.grid(alpha=.3); x.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(a.out / 'training_curves.png', dpi=150)
    print('Saved', a.out / 'training_curves.png')


if __name__ == '__main__':
    main()
