"""Step 5: INT8 quantization of the ONNX models, accuracy and latency against fp32 ONNX.

Two ONNX Runtime methods are compared:
  dynamic  weights stored as INT8, activations quantized on the fly. In ConvNeXt this covers the MatMul
           (MLP / linear) layers only; convolutions stay fp32. No calibration data needed.
  static   weights and activations INT8 (QDQ format, per-channel weights), activation ranges from
           calibration on --calib frames drawn from the TRAINING drives of fold 0.
Accuracy is measured on the fold 0 VALIDATION drives (every --stride-th frame), never the test set, so
calibration and evaluation frames never come from the same drive.
Latency: batch 1, rounds alternating fp32 / dynamic / static, same settings as benchmark_interleaved.py.

Usage (from the repository root, after deploy/export_onnx.py):
  py -3.10 deploy/quantize_int8.py --data-root "../final_Project" [--stride 10] [--calib 256] [--rounds 3]
Writes deploy/onnx/{view}_int8_{method}.onnx (git-ignored) and deploy/results/int8_quantization.csv
"""
import argparse
import os
import sys

import numpy as np
import onnxruntime as ort
import pandas as pd
import torch
from onnxruntime.quantization import (CalibrationDataReader, QuantFormat, QuantType, quantize_dynamic,
                                      quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from benchmark_latency import time_model  # noqa: E402
from frontgray_tta import FrontGrayGapDataset  # noqa: E402
from topdown_utils import TopDownDataset  # noqa: E402

METHODS = ('fp32', 'dynamic', 'static')


def dataset(view, root, split):
    csv = os.path.join(root, 'processed_data', 'master_index_cv.csv')
    if view == 'td':
        return TopDownDataset(csv, os.path.join(root, 'processed_data', 'topdown_memmap.dat'), split=split,
                              cv_fold=0, offsets=list(range(-8, 9)), is_eval=True, use_aug=False)
    return FrontGrayGapDataset(csv, os.path.join(root, 'processed_data', 'fullimage_memmap.dat'),
                               split=split, cv_fold=0, eval_gap=2)


class Calib(CalibrationDataReader):
    def __init__(self, ds):
        self.it = iter(DataLoader(ds, batch_size=1, shuffle=False, num_workers=4))

    def get_next(self):
        batch = next(self.it, None)
        return None if batch is None else {'input': batch[0].numpy()}


def session(path, threads=None):
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds processed_data/')
    ap.add_argument('--stride', type=int, default=10, help='evaluate every n-th validation frame')
    ap.add_argument('--calib', type=int, default=256, help='calibration frames from the training drives')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--runs', type=int, default=200)
    args = ap.parse_args()

    onnx_dir = os.path.join(HERE, 'onnx')
    paths = {}
    for view in ('td', 'fg'):
        fp32 = os.path.join(onnx_dir, f'{view}.onnx')
        if not os.path.exists(fp32):
            sys.exit(f'{fp32} not found: run deploy/export_onnx.py first')
        pre = os.path.join(onnx_dir, f'{view}_pre.onnx')
        quant_pre_process(fp32, pre)
        paths[view, 'fp32'] = fp32
        paths[view, 'dynamic'] = os.path.join(onnx_dir, f'{view}_int8_dynamic.onnx')
        paths[view, 'static'] = os.path.join(onnx_dir, f'{view}_int8_static.onnx')
        quantize_dynamic(pre, paths[view, 'dynamic'], weight_type=QuantType.QInt8,
                         op_types_to_quantize=['MatMul'])  # ConvInteger has no CPU kernel in ONNX Runtime
        train = dataset(view, args.data_root, 'Training')
        rng = np.random.default_rng(0)
        calib = Subset(train, sorted(rng.choice(len(train), args.calib, replace=False).tolist()))
        quantize_static(pre, paths[view, 'static'], Calib(calib), quant_format=QuantFormat.QDQ,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8, per_channel=True)
        os.remove(pre)
        print(f'{view}: quantized (calibration on {args.calib} training frames)', flush=True)

    # Accuracy on validation fold 0
    rows = {}
    for view in ('td', 'fg'):
        ds = dataset(view, args.data_root, 'Validation')
        ds = Subset(ds, range(0, len(ds), args.stride))
        sess = {m: session(paths[view, m]) for m in METHODS}
        preds, ys = {m: [] for m in METHODS}, []
        for x, y, _, _ in DataLoader(ds, batch_size=32, shuffle=False, num_workers=4):
            for m in METHODS:
                preds[m].append(sess[m].run(None, {'input': x.numpy()})[0].ravel() * 100.0)
            ys.append(y.numpy().ravel() * 100.0)
        ys = np.concatenate(ys)
        base = np.concatenate(preds['fp32'])
        for m in METHODS:
            p = np.concatenate(preds[m])
            d = np.abs(p - base)
            rows[view, m] = {'view': view, 'method': m, 'frames': len(ys),
                             'onnx_MB': os.path.getsize(paths[view, m]) / 2 ** 20,
                             'rmse': np.sqrt(np.mean((p - ys) ** 2)), 'bias': np.mean(p - ys),
                             'max_abs_diff_vs_fp32': d.max(), 'mean_abs_diff_vs_fp32': d.mean()}
            print(f'{view} {m:7s}: RMSE {rows[view, m]["rmse"]:.4f}, '
                  f'mean |diff vs fp32| {d.mean():.4f} km/h, max {d.max():.3f}', flush=True)

    # Latency, alternating methods within each round
    times = {k: [] for k in rows}
    for r in range(1, args.rounds + 1):
        for view in ('td', 'fg'):
            for m in METHODS:
                s = session(paths[view, m], args.threads)
                fn = lambda x, s=s: s.run(None, {'input': x})  # noqa: E731
                x = (torch.randn(1, *s.get_inputs()[0].shape[1:])).numpy()
                t = time_model(fn, x, 'cpu', args.warmup, args.runs)
                times[view, m].append(np.median(t))
                print(f'round {r}  {view} {m:7s}: median {np.median(t):5.1f} ms', flush=True)

    out = pd.DataFrame([{**rows[k], 'latency_median_ms': np.median(v), 'latency_min_ms': min(v),
                         'latency_max_ms': max(v), 'rounds': args.rounds, 'runs': args.runs,
                         'threads': args.threads, 'calib_frames': args.calib} for k, v in times.items()])
    print('\n' + out[['view', 'method', 'onnx_MB', 'rmse', 'bias', 'mean_abs_diff_vs_fp32', 'latency_median_ms',
                      'latency_min_ms', 'latency_max_ms']].to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    path = os.path.join(HERE, 'results', 'int8_quantization.csv')
    out.to_csv(path, index=False)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
