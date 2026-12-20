"""Hypothesis B: is the over-prediction on drives 400/413 constant over the whole drive, or concentrated in episodes?

Uses only predictions that are already saved (no new test-set evaluation):
  test drives        mean of the 3 CV fold models' saved test predictions
                     (top-down TopDown17S: test_preds_..._fold{k}.csv, front FGN15 gap 2 + flip: gaptta_..._Testing.csv)
  validation drives  the out-of-fold prediction of the one fold model that did not train on that drive
Each drive is 1200 frames (60 s at 20 fps). Error = prediction - true speed, so positive = over-prediction.

Usage (from the repository root):
  py -3.10 analysis/plot_error_over_time.py --data-root "../final_Project" [--drives 400 413 379 23] [--window 41]
Writes analysis/figures/error_over_time.png and analysis/results/error_over_time_summary.csv
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

KEY = ['set_id', 'frame_id']
FPS = 20
HERE = os.path.dirname(os.path.abspath(__file__))


def fg_from_gaptta(d):
    return (d.g2 + d.g2_flip) / 2


def load_drive(out, index, drive):
    row = index[index.set_id.str.endswith(f'_{drive}')].iloc[0]
    sid, fold = row.set_id, int(row.cv_fold)
    if fold == -1:  # test drive: average the 3 fold models (none of them trained on it)
        td = pd.concat([pd.read_csv(f'{out}/test_preds_CV_ConvNeXt_TopDown17S_fold{k}.csv') for k in range(3)])
        td = td[td.set_id == sid].groupby('frame_id').pred.mean().rename('td')
        fg = pd.concat([pd.read_csv(f'{out}/gaptta_CV_FGN15_fold{k}_Testing.csv') for k in range(3)])
        fg = fg[fg.set_id == sid].assign(fg=fg_from_gaptta).groupby('frame_id').fg.mean()
        source = 'test, mean of 3 fold models'
    else:           # validation drive: its own out-of-fold model
        td = pd.read_csv(f'{out}/oof_preds_CV_ConvNeXt_TopDown17S_fold{fold}.csv')
        td = td[td.set_id == sid].set_index('frame_id').pred_speed.rename('td')
        fg = pd.read_csv(f'{out}/gaptta_CV_FGN15_fold{fold}_Validation.csv')
        fg = fg[fg.set_id == sid].assign(fg=fg_from_gaptta).set_index('frame_id').fg
        source = f'validation, fold {fold} OOF'
    truth = index[index.set_id == sid].set_index('frame_id').speed.rename('true')
    d = pd.concat([truth, td, fg], axis=1).sort_index()
    assert len(d) == 1200 and not d.isna().any().any(), f'{sid}: missing frames'
    return sid, source, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds processed_data/ and outputs/')
    ap.add_argument('--drives', nargs='+', default=['400', '413', '379', '23'])
    ap.add_argument('--window', type=int, default=41, help='centred rolling-mean window for the error curves (frames)')
    args = ap.parse_args()

    out = os.path.join(args.data_root, 'outputs')
    index = pd.read_csv(os.path.join(args.data_root, 'processed_data', 'master_index_cv.csv'))

    fig, axes = plt.subplots(len(args.drives), 2, figsize=(14, 3.2 * len(args.drives)), sharex=True)
    axes = np.atleast_2d(axes)
    rows = []
    for i, drive in enumerate(args.drives):
        sid, source, d = load_drive(out, index, drive)
        t = d.index.values / FPS
        for view in ('td', 'fg'):
            e = d[view] - d.true
            q = np.array_split(e.values, 4)  # bias per 15-second quarter: constant offset or episodes?
            rows.append({'drive': drive, 'source': source, 'view': view, 'speed_mean': d.true.mean(),
                         'bias': e.mean(), 'rmse': np.sqrt((e ** 2).mean()),
                         **{f'bias_q{j + 1}': qq.mean() for j, qq in enumerate(q)},
                         'share_frames_over': (e > 0).mean()})

        ax = axes[i, 0]
        ax.plot(t, d.true, 'k', lw=1.5, label='true')
        ax.plot(t, d.td, lw=0.7, alpha=0.8, label='top-down')
        ax.plot(t, d.fg, lw=0.7, alpha=0.8, label='front')
        ax.set_ylabel('km/h')
        ax.set_title(f'drive {drive} ({source}): speed', fontsize=9)
        ax = axes[i, 1]
        for view, name in (('td', 'top-down'), ('fg', 'front')):
            ax.plot(t, (d[view] - d.true).rolling(args.window, center=True, min_periods=1).mean(), lw=1.2, label=name)
        ax.axhline(0, color='k', lw=0.8)
        ax.set_ylabel('error km/h')
        ax.set_title(f'drive {drive}: error, {args.window}-frame rolling mean', fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel('time (s)')
    axes[0, 0].legend(fontsize=8)
    axes[0, 1].legend(fontsize=8)
    fig.tight_layout()

    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    fig_path = os.path.join(HERE, 'figures', 'error_over_time.png')
    fig.savefig(fig_path, dpi=120)
    summary = pd.DataFrame(rows)
    summary.to_csv(os.path.join(HERE, 'results', 'error_over_time_summary.csv'), index=False)
    print(summary.to_string(index=False, float_format=lambda v: f'{v:.2f}'))
    print(f'\nsaved {fig_path}')


if __name__ == '__main__':
    main()
