"""Steps 2 and 4: model inference latency, PyTorch or ONNX Runtime, batch 1, one prediction per call.

Measures one forward pass of each architecture with its real checkpoint:
  top-down  ConvNeXt-Tiny, 17 RGB top-down frames -> input 1 x 51 x 192 x 96
  front     ConvNeXt-Nano, 10-channel grey stack  -> input 1 x 10 x 144 x 256
All 12 top-down models share one architecture, and so do all 5 front models, so the full ensemble cost is
estimated as (measured time per pass) x (number of passes). That estimate is labelled as such in the output.
Only the network is timed: no image decoding, top-down warping or memmap reads (those come later, in the API).

Usage (from the repository root):
  py -3.10 deploy/benchmark_latency.py --data-root "../final_Project" [--backend pytorch|onnx] [--device cpu] [--threads 16] [--runs 200]
Writes deploy/results/latency_{backend}_{device}.csv
"""
import argparse
import os
import platform
import sys
import time

import numpy as np
import pandas as pd
import onnxruntime as ort
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from model_zoo import INPUT_SHAPE, build as build_torch  # noqa: E402

# Forward passes per output frame in the submitted system (src/final_test_eval.py), worst case:
#   top-down: 12 models x (stride 1 + stride 2, the stride-2 pass is used below 55 km/h)        = 24
#   front:     5 models x (gaps 1, 2 and 3, gap 3 below 60 km/h) x (plain + flip)               = 30
ENSEMBLE_PASSES = {'td': 24, 'fg': 30}


def build(view, root, backend, threads):
    """Returns (predict function taking a numpy batch, input shape, parameter count)."""
    model = build_torch(view, root)
    n_params = sum(p.numel() for p in model.parameters())
    shape = (1, *INPUT_SHAPE[view])
    if backend == 'onnx':
        path = os.path.join(HERE, 'onnx', f'{view}.onnx')
        if not os.path.exists(path):
            sys.exit(f'{path} not found: run deploy/export_onnx.py first')
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
        sess = ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])
        return (lambda x: sess.run(None, {'input': x})), shape, n_params
    return model, shape, n_params


def time_model(model, x, device, warmup, runs):
    times = []
    with torch.inference_mode():
        for i in range(warmup + runs):
            if device == 'cuda':
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(x)
            if device == 'cuda':
                torch.cuda.synchronize()
            if i >= warmup:
                times.append((time.perf_counter() - t0) * 1000)
    return np.array(times)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds outputs/ (the checkpoints)')
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--backend', default='pytorch', choices=['pytorch', 'onnx'], help='onnx runs on the CPU only')
    ap.add_argument('--threads', type=int, default=None, help='torch CPU threads (default: torch default)')
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--runs', type=int, default=200)
    args = ap.parse_args()

    if args.backend == 'onnx' and args.device != 'cpu':
        sys.exit('the onnx backend is measured on the CPU only')
    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cpu = platform.processor()
    try:
        import subprocess
        cpu = subprocess.run(['powershell', '-c', '(Get-CimInstance Win32_Processor).Name'],
                             capture_output=True, text=True).stdout.strip() or cpu
    except OSError:
        pass
    env = {'backend': args.backend, 'device': args.device, 'cpu': cpu, 'torch_threads': torch.get_num_threads(), 'torch': torch.__version__,
           'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else ''}
    print(env)

    rows = []
    for view in ('td', 'fg'):
        model, shape, n_params = build(view, args.data_root, args.backend, args.threads)
        if args.backend == 'onnx':
            x = torch.randn(shape).numpy()  # latency does not depend on pixel values
        else:
            model = model.to(args.device)
            x = torch.randn(shape, device=args.device)
        t = time_model(model, x, args.device, args.warmup, args.runs)
        rows.append({'view': view, 'input': 'x'.join(map(str, shape)), 'params_M': n_params / 1e6,
                     'median_ms': np.median(t), 'p90_ms': np.percentile(t, 90), 'p99_ms': np.percentile(t, 99),
                     'runs': args.runs, 'ensemble_passes': ENSEMBLE_PASSES[view],
                     'ensemble_ms_estimated': np.median(t) * ENSEMBLE_PASSES[view], **env})
        print(f'{view}: median {np.median(t):.1f} ms, p90 {np.percentile(t, 90):.1f} ms', flush=True)

    out = pd.DataFrame(rows)
    single = out.median_ms.sum()
    full = out.ensemble_ms_estimated.sum()
    print('\n' + out[['view', 'input', 'params_M', 'median_ms', 'p90_ms', 'p99_ms', 'ensemble_passes',
                      'ensemble_ms_estimated']].to_string(index=False, float_format=lambda v: f'{v:.1f}'))
    print(f'\none model per view (td + fg):         {single:.1f} ms per prediction (measured)')
    print(f'submitted ensemble, worst case:      {full:.0f} ms per prediction (estimated = passes x median)')
    print(f'camera frame budget at 20 fps:       50 ms')
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    path = os.path.join(HERE, 'results', f'latency_{args.backend}_{args.device}.csv')
    out.to_csv(path, index=False)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
