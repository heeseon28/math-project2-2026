"""Render stored training-only tuning results; no model fitting or test access.

python3 2/experiments/plot_tuning.py
Requires matplotlib (see 2/analysis/requirements.txt).
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_grid(path):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ('k', 'alpha', 'precision', 'recall', 'f1'):
            row[key] = float(row[key]) if row[key] else float('nan')
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path,
                        default=Path(__file__).resolve().parents[1] / 'results' / 'precision')
    args = parser.parse_args()
    folder = args.results
    selected = json.loads((folder / 'selection.json').read_text())
    rows = read_grid(folder / 'manual_grid.csv') + read_grid(folder / 'automatic_grid.csv')
    minimum = selected['policy']['min_recall']
    auto = selected['selections']['selected_auto']
    panels = [(name, selected['best_by_set'][name]) for name in ('F1', 'F2', 'F3', 'F4', 'F5')]
    if auto:
        panels.append((auto['candidate'], auto))
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False,
                         'font.size': 10, 'axes.grid': True, 'grid.alpha': .2})
    for mode in ('k', 'alpha'):
        fig, axes = plt.subplots(2, 3, figsize=(14, 8))
        for ax, (name, choice) in zip(axes.flat, panels):
            candidates = [r for r in rows if r['candidate'] == name]
            if mode == 'k':
                fixed = 1e-5
                curve = sorted([r for r in candidates if r['alpha'] == fixed], key=lambda r: r['k'])
                caption = 'alpha=1e-5 (fixed)'
                metrics = ('precision', 'recall', 'f1')
            else:
                fixed = choice['k'] if choice else 1.0
                curve = sorted([r for r in candidates if r['k'] == fixed], key=lambda r: r['alpha'])
                caption = f'k={fixed:g} (fixed)'
                metrics = ('precision', 'recall', 'f1')
            for metric, color, marker in zip(metrics, ('#2166ac', '#d6604d', '#4d9221'), ('o', 's', '^')):
                ax.plot([r[mode] for r in curve], [r[metric] for r in curve],
                        label=metric, color=color, marker=marker, markersize=4)
            ax.axhline(minimum, color='#777777', ls=':', lw=1, label='recall floor')
            ax.set(xscale='log', ylim=(0, 1.04), xlabel=mode, ylabel='Pooled OOF score',
                   title=f'{name}: {caption}')
            ax.legend(loc='lower left', fontsize=8)
        for ax in list(axes.flat)[len(panels):]:
            ax.set_visible(False)
        fig.suptitle(f'{mode} sensitivity on training-only CV (seed 42)\n'
                     'Selection uses precision subject to recall >= ' + f'{minimum:.0%}', fontsize=14)
        fig.tight_layout(rect=(0, 0, 1, .92))
        fig.savefig(folder / f'{mode}_sensitivity.png', dpi=140)
        plt.close(fig)
    print(f'Wrote k_sensitivity.png and alpha_sensitivity.png to {folder}')


if __name__ == '__main__':
    main()
