"""Step 4b: PyTorch vs ONNX Runtime latency, alternated in rounds, to check that the numbers are stable.

Two single runs on the same code gave very different PyTorch medians (50.7 vs 25.2 ms for top-down), so one
run is not enough. This script loads every model once, then runs rounds of
    pytorch td, onnx td, pytorch fg, onnx fg
so both backends see the same machine state in every round. Each round reports the median of --runs passes.
The spread between rounds says how far a single number can be trusted.
The machine state (AC power, battery %, Windows power plan) is recorded at the start and at the end.

Usage (from the repository root, after deploy/export_onnx.py):
  py -3.10 deploy/benchmark_interleaved.py --data-root "../final_Project" [--rounds 3] [--threads 16] [--runs 200]
Writes deploy/results/latency_interleaved_cpu.csv (one row per round, backend and view)
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from benchmark_latency import ENSEMBLE_PASSES, build, time_model  # noqa: E402


def ps(cmd):
    try:
        return subprocess.run(['powershell', '-c', cmd], capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ''


def machine_state():
    # BatteryStatus 2 = on AC power (Win32_Battery); empty on a desktop without a battery
    status = ps('(Get-CimInstance Win32_Battery).BatteryStatus')
    charge = ps('(Get-CimInstance Win32_Battery).EstimatedChargeRemaining')
    plan = ps('powercfg /getactivescheme')
    plan = plan[plan.find('(') + 1:plan.rfind(')')] if '(' in plan else plan
    return {'on_ac': {'2': True, '': None}.get(status, False), 'battery_pct': charge, 'power_plan': plan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, help='folder that holds outputs/ (the checkpoints)')
    ap.add_argument('--rounds', type=int, default=3)
    ap.add_argument('--threads', type=int, default=16)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--runs', type=int, default=200)
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    cpu = ps('(Get-CimInstance Win32_Processor).Name')
    start = machine_state()
    print({'cpu': cpu, 'threads': args.threads, 'torch': torch.__version__, **start}, flush=True)
    if start['on_ac'] is False:
        print('WARNING: running on battery, results will be slower and noisier', flush=True)

    models = {}
    for view in ('td', 'fg'):
        for backend in ('pytorch', 'onnx'):
            fn, shape, _ = build(view, args.data_root, backend, args.threads)
            x = torch.randn(shape)  # latency does not depend on pixel values
            models[backend, view] = (fn, x.numpy() if backend == 'onnx' else x)

    rows = []
    for r in range(1, args.rounds + 1):
        for view in ('td', 'fg'):
            for backend in ('pytorch', 'onnx'):
                fn, x = models[backend, view]
                t = time_model(fn, x, 'cpu', args.warmup, args.runs)
                rows.append({'round': r, 'backend': backend, 'view': view, 'median_ms': np.median(t),
                             'p90_ms': np.percentile(t, 90), 'p99_ms': np.percentile(t, 99), 'runs': args.runs})
                print(f'round {r}  {backend:7s} {view}: median {np.median(t):5.1f} ms, '
                      f'p90 {np.percentile(t, 90):5.1f} ms', flush=True)
    end = machine_state()

    out = pd.DataFrame(rows)
    for k, v in {'cpu': cpu, 'threads': args.threads, 'torch': torch.__version__}.items():
        out[k] = v
    for k in start:
        out[f'{k}_start'], out[f'{k}_end'] = start[k], end[k]

    # Summary: median over rounds, and the spread (max-min) between round medians
    s = out.groupby(['backend', 'view']).median_ms.agg(['median', 'min', 'max']).unstack('view')
    print('\nper-round medians (ms), over', args.rounds, 'rounds:')
    for backend in ('pytorch', 'onnx'):
        td, fg = s.loc[backend, ('median', 'td')], s.loc[backend, ('median', 'fg')]
        print(f'  {backend:7s} td {td:5.1f} [{s.loc[backend, ("min", "td")]:.1f}-{s.loc[backend, ("max", "td")]:.1f}]'
              f'  fg {fg:5.1f} [{s.loc[backend, ("min", "fg")]:.1f}-{s.loc[backend, ("max", "fg")]:.1f}]'
              f'  one per view {td + fg:5.1f}'
              f'  ensemble est. {td * ENSEMBLE_PASSES["td"] + fg * ENSEMBLE_PASSES["fg"]:.0f}')
    for view in ('td', 'fg'):
        ratio = (out[out.backend == 'pytorch'].set_index('round').query('view == @view').median_ms /
                 out[out.backend == 'onnx'].set_index('round').query('view == @view').median_ms)
        print(f'  speed-up onnx vs pytorch, {view}: ' + ', '.join(f'{v:.2f}x' for v in ratio))
    print('machine state at end:', end)

    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    path = os.path.join(HERE, 'results', 'latency_interleaved_cpu.csv')
    out.to_csv(path, index=False)
    print(f'saved {path}')


if __name__ == '__main__':
    main()
