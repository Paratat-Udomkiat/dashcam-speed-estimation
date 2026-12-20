"""Step 3: export both models to ONNX and check that ONNX Runtime gives the same predictions as PyTorch.

The check runs on real validation inputs (fold 0 held-out drives, never the test set), both in fp32 on the CPU:
  - per-frame difference |onnx - pytorch| in km/h (max, p99)
  - RMSE against the true speed for both, which must agree
Use --stride to check every n-th validation frame (the full fold is 27,600 frames).

Usage (from the repository root):
  py -3.10 deploy/export_onnx.py --data-root "../final_Project" [--stride 10]
Writes deploy/onnx/{td,fg}.onnx (git-ignored) and deploy/results/onnx_parity.csv
"""
import argparse
import os
import sys

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from model_zoo import INPUT_SHAPE, build  # noqa: E402
from frontgray_tta import FrontGrayGapDataset  # noqa: E402
from topdown_utils import TopDownDataset  # noqa: E402

OPSET = 17


def val_dataset(view, root):
    csv = os.path.join(root, 'processed_data', 'master_index_cv.csv')
    if view == 'td':
        return TopDownDataset(csv, os.path.join(root, 'processed_data', 'topdown_memmap.dat'), split='Validation',
                              cv_fold=0, offsets=list(range(-8, 9)), is_eval=True, use_aug=False)
    return FrontGrayGapDataset(csv, os.path.join(root, 'processed_data', 'fullimage_memmap.dat'),
                               split='Validation', cv_fold=0, eval_gap=2)


def export(model, view, path):
    x = torch.randn(1, *INPUT_SHAPE[view])
    torch.onnx.export(model, x, path, input_names=['input'], output_names=['speed_div_100'], opset_version=OPSET,
                      dynamic_axes={'input': {0: 'batch'}, 'speed_div_100': {0: 'batch'}}, dynamo=False)
    onnx.checker.check_model(onnx.load(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds processed_data/ and outputs/')
    ap.add_argument('--stride', type=int, default=10, help='check every n-th validation frame')
    args = ap.parse_args()

    os.makedirs(os.path.join(HERE, 'onnx'), exist_ok=True)
    rows = []
    for view in ('td', 'fg'):
        model = build(view, args.data_root)
        path = os.path.join(HERE, 'onnx', f'{view}.onnx')
        export(model, view, path)
        sess = ort.InferenceSession(path, providers=['CPUExecutionProvider'])
        ds = val_dataset(view, args.data_root)
        ds = Subset(ds, range(0, len(ds), args.stride))
        pt, ox, ys = [], [], []
        with torch.inference_mode():
            for x, y, _, _ in DataLoader(ds, batch_size=32, shuffle=False, num_workers=4):
                pt.append(model(x).numpy().ravel() * 100.0)
                ox.append(sess.run(None, {'input': x.numpy()})[0].ravel() * 100.0)
                ys.append(y.numpy().ravel() * 100.0)
        pt, ox, ys = map(np.concatenate, (pt, ox, ys))
        diff = np.abs(ox - pt)
        rows.append({'view': view, 'frames': len(ys), 'opset': OPSET, 'onnx_MB': os.path.getsize(path) / 2 ** 20,
                     'max_abs_diff_kmh': diff.max(), 'p99_abs_diff_kmh': np.percentile(diff, 99),
                     'rmse_pytorch': np.sqrt(np.mean((pt - ys) ** 2)), 'rmse_onnx': np.sqrt(np.mean((ox - ys) ** 2))})
        print(pd.DataFrame(rows[-1:]).to_string(index=False), flush=True)

    out = pd.DataFrame(rows)
    print('\n' + out.to_string(index=False, float_format=lambda v: f'{v:.6f}'))
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    out.to_csv(os.path.join(HERE, 'results', 'onnx_parity.csv'), index=False)


if __name__ == '__main__':
    main()
