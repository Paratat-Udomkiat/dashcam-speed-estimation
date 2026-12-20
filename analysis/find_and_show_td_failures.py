"""Hypotheses E + A for the drive 400/413 over-prediction.

E: find validation drives that fail the way 400/413 do: top-down over-predicts while the front view is about right.
   (379 and 23 are not like that: there both views over-predict, which points at the drive, not the top-down model.)
A: put the top-down inputs and front frames of those drives next to 400/413 and next to drives where top-down is
   accurate at a similar speed, so the difference (if any) can be judged by eye.

Drive-level numbers use only already-saved predictions; test drives 400/413 come from the saved test predictions
(mean of the 3 CV fold models), no new test-set evaluation.

Usage (from the repository root):
  py -3.10 analysis/find_and_show_td_failures.py --data-root "../final_Project"
Writes analysis/results/td_vs_fg_bias_per_drive.csv and analysis/figures/td_failures_gallery.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

KEY = ['set_id', 'frame_id']
HERE = os.path.dirname(os.path.abspath(__file__))
N_TOTAL = 91200
TD_SHAPE = (192, 96, 3)  # top-down memmap frame: height, width, RGB


def drive_bias(out, min_speed):
    rows = []
    for k in range(3):  # validation: each drive's own out-of-fold models
        td = pd.read_csv(f'{out}/oof_preds_CV_ConvNeXt_TopDown17S_fold{k}.csv')
        fg = pd.read_csv(f'{out}/gaptta_CV_FGN15_fold{k}_Validation.csv')
        d = td.merge(fg[KEY + ['g2', 'g2_flip']], on=KEY)
        rows.append(d.assign(td=d.pred_speed, fg=(d.g2 + d.g2_flip) / 2, source=f'val fold {k}'))
    td = pd.concat([pd.read_csv(f'{out}/test_preds_CV_ConvNeXt_TopDown17S_fold{k}.csv') for k in range(3)])
    td = td.groupby(KEY).pred.mean().rename('td')
    fg = pd.concat([pd.read_csv(f'{out}/gaptta_CV_FGN15_fold{k}_Testing.csv') for k in range(3)])
    fg = fg.assign(fg=(fg.g2 + fg.g2_flip) / 2).groupby(KEY).agg(fg=('fg', 'mean'), true_speed=('true_speed', 'first'))
    rows.append(fg.join(td).reset_index().assign(source='test'))
    d = pd.concat(rows, ignore_index=True)
    d = d[d.true_speed >= min_speed]
    g = d.assign(e_td=d.td - d.true_speed, e_fg=d.fg - d.true_speed).groupby('set_id')
    s = g.agg(source=('source', 'first'), frames=('e_td', 'size'), speed=('true_speed', 'mean'),
              td_bias=('e_td', 'mean'), fg_bias=('e_fg', 'mean'))
    s['td_minus_fg'] = s.td_bias - s.fg_bias
    return s[s.frames >= 200].sort_values('td_minus_fg', ascending=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds processed_data/ and outputs/')
    ap.add_argument('--min-speed', type=float, default=60.0, help='only frames at least this fast (km/h)')
    ap.add_argument('--frames-per-drive', type=int, default=3)
    args = ap.parse_args()
    out = os.path.join(args.data_root, 'outputs')
    proc = os.path.join(args.data_root, 'processed_data')

    s = drive_bias(out, args.min_speed)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    s.to_csv(os.path.join(HERE, 'results', 'td_vs_fg_bias_per_drive.csv'))
    print(f'per drive, frames >= {args.min_speed} km/h, sorted by top-down bias minus front bias (km/h):')
    print(s.round(2).to_string())

    val = s[s.source != 'test']
    like = val[(val.td_minus_fg >= 1.5) & (val.fg_bias.abs() <= 1.0)].head(3)                # E: fails like 400/413
    good = val[(val.td_bias.abs() <= 0.5) & (val.fg_bias.abs() <= 0.5)]
    good = good.iloc[(good.speed - 90).abs().argsort()].head(2)                               # accurate, near 90 km/h
    tests = s[s.index.str.endswith(('_400', '_413'))]
    groups = [('test, over-predicted', tests), ('validation, like 400/413', like), ('validation, accurate', good)]
    print('\nvalidation drives like 400/413:', list(like.index) or 'none found with these thresholds')
    print('validation drives accurate near 90 km/h:', list(good.index))

    index = pd.read_csv(os.path.join(proc, 'master_index_cv.csv'))
    td_mem = np.memmap(os.path.join(proc, 'topdown_memmap.dat'), dtype='uint8', mode='r', shape=(N_TOTAL, *TD_SHAPE))
    drives = [(label, sid) for label, g in groups for sid in g.index]
    n = args.frames_per_drive
    fig, axes = plt.subplots(len(drives), 2 * n, figsize=(2.4 * 2 * n, 2.9 * len(drives)), squeeze=False)
    for i, (label, sid) in enumerate(drives):
        rows = index[(index.set_id == sid) & (index.speed >= args.min_speed)]
        picks = rows.iloc[np.linspace(0, len(rows) - 1, n).astype(int)]  # evenly spaced, not hand-picked
        r = s.loc[sid]
        for j, (_, row) in enumerate(picks.iterrows()):
            ax = axes[i, 2 * j]
            ax.imshow(Image.open(os.path.join(proc, row.filename)))
            ax.set_title(f'{sid.split("_")[-1]} f{row.frame_id} {row.speed:.0f} km/h', fontsize=7)
            ax = axes[i, 2 * j + 1]
            ax.imshow(td_mem[int(row.memmap_idx)])
            ax.set_title('top-down', fontsize=7)
        axes[i, 0].set_ylabel(f'{label}\ntd {r.td_bias:+.1f} / fg {r.fg_bias:+.1f}', fontsize=7)
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    os.makedirs(os.path.join(HERE, 'figures'), exist_ok=True)
    path = os.path.join(HERE, 'figures', 'td_failures_gallery.png')
    fig.savefig(path, dpi=110)
    print(f'\nsaved {path}')


if __name__ == '__main__':
    main()
