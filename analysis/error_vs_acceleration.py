"""Hypothesis D: does the top-down error grow when the speed is changing (acceleration / braking)?

The top-down model sees frames t-8..t+8 (0.8 s) but is labelled with the speed at frame t, so a speed change inside
that window might bias it. Tested on validation (out-of-fold) predictions only: 68 train+val drives, 3 CV folds.

To separate "this drive is offset" (seen on 400/413) from "the error moves with acceleration", the error is also
demeaned per drive before it is related to acceleration.

Usage (from the repository root):
  py -3.10 analysis/error_vs_acceleration.py --data-root "../final_Project"
Writes analysis/figures/error_vs_acceleration.png and analysis/results/error_vs_acceleration_bins.csv
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

KEY = ['set_id', 'frame_id']
FPS = 20
HERE = os.path.dirname(os.path.abspath(__file__))
BINS = [-np.inf, -3, -1.5, -0.5, 0.5, 1.5, 3, np.inf]  # km/h per second


def load_oof(out):
    parts = []
    for k in range(3):
        td = pd.read_csv(f'{out}/oof_preds_CV_ConvNeXt_TopDown17S_fold{k}.csv').rename(columns={'pred_speed': 'td'})
        fg = pd.read_csv(f'{out}/gaptta_CV_FGN15_fold{k}_Validation.csv')
        fg['fg'] = (fg.g2 + fg.g2_flip) / 2
        parts.append(td.merge(fg[KEY + ['fg']], on=KEY, validate='one_to_one').assign(fold=k))
    return pd.concat(parts, ignore_index=True).sort_values(KEY)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds outputs/')
    ap.add_argument('--min-speed', type=float, default=20.0, help='drop frames slower than this (km/h)')
    args = ap.parse_args()

    d = load_oof(os.path.join(args.data_root, 'outputs'))
    # acceleration of the true speed at frame t, over the same +-8 frame window the top-down model sees
    g = d.groupby('set_id').true_speed
    d['accel'] = (g.shift(-8) - g.shift(8)) / (16 / FPS)  # km/h per second
    d = d.dropna(subset=['accel'])
    d = d[d.true_speed >= args.min_speed].copy()
    for v in ('td', 'fg'):
        d[f'e_{v}'] = d[v] - d.true_speed
        d[f'e_{v}_dm'] = d[f'e_{v}'] - d.groupby('set_id')[f'e_{v}'].transform('mean')  # remove each drive's offset

    print(f'{len(d)} validation frames, {d.set_id.nunique()} drives, speed >= {args.min_speed} km/h\n')
    print('Spearman rank correlation with acceleration (per-drive offset removed):')
    for v in ('td', 'fg'):
        r_s, p_s = spearmanr(d.accel, d[f'e_{v}_dm'])
        r_a, p_a = spearmanr(d.accel.abs(), d[f'e_{v}_dm'].abs())
        print(f'  {v}: signed error vs acceleration {r_s:+.3f} (p={p_s:.1e})   |error| vs |acceleration| {r_a:+.3f} (p={p_a:.1e})')

    # per-drive check, so one long drive cannot carry the result
    per = d.groupby('set_id').apply(lambda x: spearmanr(x.accel, x.e_td_dm)[0] if x.accel.std() > 0.3 else np.nan,
                                    include_groups=False).dropna()
    print(f'\nper drive (td, drives with speed changes): median r {per.median():+.3f}, '
          f'{(per > 0).sum()} of {len(per)} drives positive')

    d['bin'] = pd.cut(d.accel, BINS)
    tab = d.groupby('bin', observed=True).agg(frames=('accel', 'size'), td_bias=('e_td', 'mean'), td_bias_dm=('e_td_dm', 'mean'),
                                             td_rmse=('e_td', lambda e: np.sqrt((e ** 2).mean())),
                                             fg_bias=('e_fg', 'mean'), fg_bias_dm=('e_fg_dm', 'mean'),
                                             fg_rmse=('e_fg', lambda e: np.sqrt((e ** 2).mean())))
    print('\nby acceleration bin (km/h per s; *_dm = per-drive offset removed):')
    print(tab.to_string(float_format=lambda v: f'{v:.2f}'))

    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    tab.to_csv(os.path.join(HERE, 'results', 'error_vs_acceleration_bins.csv'))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(tab))
    labels = [str(b) for b in tab.index]
    for ax, col, title in ((axes[0], 'bias', 'mean error'), (axes[1], 'bias_dm', 'mean error, per-drive offset removed')):
        ax.bar(x - 0.2, tab[f'td_{col}'], 0.4, label='top-down')
        ax.bar(x + 0.2, tab[f'fg_{col}'], 0.4, label='front')
        ax.axhline(0, color='k', lw=0.8)
        ax.set_xticks(x, labels, rotation=30, fontsize=8)
        ax.set_xlabel('acceleration (km/h per s)')
        ax.set_ylabel('km/h')
        ax.set_title(f'{title} (validation OOF)', fontsize=9)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    path = os.path.join(HERE, 'figures', 'error_vs_acceleration.png')
    fig.savefig(path, dpi=120)
    print(f'\nsaved {path}')


if __name__ == '__main__':
    main()
