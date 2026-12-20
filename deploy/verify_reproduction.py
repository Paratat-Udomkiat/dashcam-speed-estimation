"""Step 0: check that the saved checkpoints still reproduce the saved out-of-fold (OOF) predictions.

Every later number (latency, ONNX, INT8, API) is built on these checkpoints, so first prove that loading them
in today's environment gives the same predictions as the run that produced the README results.

For each CV fold k it re-runs, on that fold's held-out drives (never the test set):
  - top-down  CV_ConvNeXt_TopDown17S_fold{k}: 17 frames (t-8..t+8)  vs outputs/oof_preds_..._fold{k}.csv  (pred_speed)
  - front     CV_FGN15_fold{k}: gap 2, plain + flip                 vs outputs/gaptta_..._fold{k}_Validation.csv (g2, g2_flip)

Usage (from the repository root):
  py -3.10 deploy/verify_reproduction.py --data-root "../final_Project" [--folds 0 1 2] [--views td fg]
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import timm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from frontgray_tta import FrontGrayGapDataset  # noqa: E402
from topdown_utils import TopDownDataset, get_convnext_tiny_topdown  # noqa: E402

KEY = ['set_id', 'frame_id']


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def run_topdown(root, k):
    tag = f'CV_ConvNeXt_TopDown17S_fold{k}'
    ds = TopDownDataset(os.path.join(root, 'processed_data', 'master_index_cv.csv'),
                        os.path.join(root, 'processed_data', 'topdown_memmap.dat'),
                        split='Validation', cv_fold=k, offsets=list(range(-8, 9)), is_eval=True, use_aug=False)
    model = get_convnext_tiny_topdown(num_frames=17).cuda().eval()
    ckpt = torch.load(os.path.join(root, 'outputs', f'ckpt_{tag}_latest.pth'), map_location='cuda')
    model.load_state_dict(ckpt['model_state_dict'])
    rows = []
    with torch.no_grad():
        for x, y, s, f in DataLoader(ds, batch_size=64, shuffle=False, num_workers=4, pin_memory=True):
            with torch.amp.autocast('cuda'):  # same precision as the original OOF pass in train_topdown.py
                p = (model(x.cuda()) * 100.0).float().cpu().numpy().ravel()
            rows.append(pd.DataFrame({'set_id': list(s), 'frame_id': f.numpy(),
                                      'true_speed': y.numpy().ravel() * 100.0, 'new': p}))
    new = pd.concat(rows, ignore_index=True)
    old = pd.read_csv(os.path.join(root, 'outputs', f'oof_preds_{tag}.csv'))
    d = old.merge(new.drop(columns='true_speed'), on=KEY, validate='one_to_one')
    return tag, len(old), len(new), d, [('pred_speed', 'new')]


def run_front(root, k):
    tag = f'CV_FGN15_fold{k}'
    ds = FrontGrayGapDataset(os.path.join(root, 'processed_data', 'master_index_cv.csv'),
                             os.path.join(root, 'processed_data', 'fullimage_memmap.dat'),
                             split='Validation', cv_fold=k, eval_gap=2)
    model = timm.create_model('convnext_nano.in12k_ft_in1k', pretrained=False, in_chans=10, num_classes=1).cuda().eval()
    model.load_state_dict(torch.load(os.path.join(root, 'outputs', f'ckpt_{tag}_latest.pth'), map_location='cuda')['model'])
    rows = []
    with torch.no_grad():
        for x, y, s, f in DataLoader(ds, batch_size=128, shuffle=False, num_workers=4, pin_memory=True):
            x = x.cuda(non_blocking=True)
            with torch.autocast('cuda', dtype=torch.bfloat16):  # same precision as fg_gap_tta_nano.py
                p = (model(x).float() * 100.0).cpu().numpy().ravel()
                pf = (model(torch.flip(x, dims=[3])).float() * 100.0).cpu().numpy().ravel()
            rows.append(pd.DataFrame({'set_id': list(s), 'frame_id': f.numpy(), 'new': p, 'new_flip': pf}))
    new = pd.concat(rows, ignore_index=True)
    old = pd.read_csv(os.path.join(root, 'outputs', f'gaptta_{tag}_Validation.csv'))
    d = old.merge(new, on=KEY, validate='one_to_one')
    return tag, len(old), len(new), d, [('g2', 'new'), ('g2_flip', 'new_flip')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds processed_data/ and outputs/')
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--views', nargs='+', default=['td', 'fg'], choices=['td', 'fg'])
    args = ap.parse_args()

    report = []
    for k in args.folds:
        for view in args.views:
            tag, n_old, n_new, d, cols = (run_topdown if view == 'td' else run_front)(args.data_root, k)
            for old_c, new_c in cols:
                diff = np.abs(d[old_c] - d[new_c])
                report.append({'model': tag, 'column': old_c, 'rows_saved': n_old, 'rows_rerun': n_new,
                               'rows_matched': len(d), 'rmse_saved': rmse(d[old_c], d.true_speed),
                               'rmse_rerun': rmse(d[new_c], d.true_speed),
                               'max_abs_diff': float(diff.max()), 'p99_abs_diff': float(diff.quantile(0.99))})
            print(pd.DataFrame(report[-len(cols):]).to_string(index=False), flush=True)

    out = pd.DataFrame(report)
    print('\n=== summary (km/h) ===')
    print(out.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'verify_reproduction.csv')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out.to_csv(path, index=False)
    print(f'\nsaved {path}')


if __name__ == '__main__':
    main()
