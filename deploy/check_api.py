"""Step 7 check: the HTTP API, fed raw camera JPEGs one by one, must give the same speeds as the offline
single system computed from the preprocessed caches (deploy/tradeoff_oof.py, causal window 9, same ONNX models).

Drives come from the fold 0 validation set (never the test set). For each drive:
  api      every raw JPEG posted in order to /streams/{id}/frames through FastAPI's TestClient, then /end
  offline  td / fg predictions from the memmap caches through the training datasets, blended, trailing
           median + mean over 9, minus the same bias
Reports the max |api - offline| (preprocessing + streaming logic), RMSE vs the true speed, and the API time
per frame (JPEG decode + both views + both models).

Usage (from the repository root):
  py -3.10 deploy/check_api.py --data-root "../final_Project" [--drives 14 23]
Writes deploy/results/api_check.csv
"""
import argparse
import os
import sys
import time

import numpy as np
import onnxruntime as ort
import pandas as pd
from fastapi.testclient import TestClient
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from deploy.api.app import app  # noqa: E402
from deploy.api.predictor import BIAS, WINDOW  # noqa: E402
from quantize_int8 import dataset  # noqa: E402
from tradeoff_oof import blend, smooth  # noqa: E402


def offline(root, set_id):
    out = {}
    for view, f in (('td', 'td_int8_dynamic.onnx'), ('fg', 'fg.onnx')):
        ds = dataset(view, root, 'Validation')
        rows = np.flatnonzero(ds.set_ids == set_id)
        sess = ort.InferenceSession(os.path.join(HERE, 'onnx', f), providers=['CPUExecutionProvider'])
        p, fids = [], []
        # batch 1 as in the API: dynamic INT8 picks its activation scale per batch, so batch 32 differs slightly
        for x, _, _, fr in DataLoader(Subset(ds, rows), batch_size=1, num_workers=4):
            p.append(sess.run(None, {'input': x.numpy()})[0].ravel() * 100.0)
            fids += fr.tolist()
        out[view] = pd.Series(np.concatenate(p), index=fids).sort_index()
    raw = blend(out['td'].values, out['fg'].values)
    return pd.Series(smooth(raw, np.zeros(len(raw)), WINDOW, False) - BIAS, index=out['td'].index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--drives', nargs='+', default=['14', '23'])
    args = ap.parse_args()

    idx = pd.read_csv(os.path.join(args.data_root, 'processed_data', 'master_index_cv.csv'))
    raw_dir = os.path.join(args.data_root, 'Comma_2k19_Driving_Dataset', 'Comma_2k19_Driving_Dataset')
    client = TestClient(app)
    rows = []
    for n in args.drives:
        set_id = f'Training_Comma_2k19_{n}'
        d = idx[idx.set_id == set_id].sort_values('frame_id')
        assert len(d) and (d.cv_fold == 0).all(), f'{set_id} is not a fold 0 validation drive'
        sid = client.post('/streams').json()['stream_id']
        preds, ms = [], []
        for r in d.itertuples():
            split, folder = r.set_id.split('_', 1)
            with open(os.path.join(raw_dir, split, folder, r.filename[len(r.set_id) + 1:]), 'rb') as fh:
                body = fh.read()
            t0 = time.perf_counter()
            res = client.post(f'/streams/{sid}/frames', content=body, headers={'content-type': 'image/jpeg'})
            ms.append((time.perf_counter() - t0) * 1000)
            assert res.status_code == 200, res.text
            preds += res.json()['predictions']
        preds += client.post(f'/streams/{sid}/end').json()['predictions']
        api = pd.Series([p['speed_kmh'] for p in preds], index=[p['frame'] for p in preds])
        assert list(api.index) == list(range(len(d))), 'API skipped or repeated frames'
        ref = offline(args.data_root, set_id)
        true = d.set_index('frame_id').speed
        diff = np.abs(api.values - ref.reindex(api.index).values)
        rows.append({'set_id': set_id, 'frames': len(d), 'max_abs_diff_api_vs_offline': diff.max(),
                     'mean_abs_diff_api_vs_offline': diff.mean(),
                     'rmse_api': np.sqrt(np.mean((api.values - true.values) ** 2)),
                     'rmse_offline': np.sqrt(np.mean((ref.values - true.values) ** 2)),
                     'request_ms_median': np.median(ms), 'request_ms_p90': np.percentile(ms, 90),
                     'request_ms_p99': np.percentile(ms, 99)})
        print(pd.DataFrame(rows[-1:]).to_string(index=False), flush=True)

    out = pd.DataFrame(rows)
    os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    out.to_csv(os.path.join(HERE, 'results', 'api_check.csv'), index=False)
    print('\n' + out.to_string(index=False, float_format=lambda v: f'{v:.4f}'))


if __name__ == '__main__':
    main()
