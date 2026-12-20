"""Demo client: stream one drive's raw frames to a running API and print predicted vs true speed.

Start the API first (uvicorn or docker compose), then from the repository root:
  py -3.10 deploy/demo_stream.py --data-root "../final_Project" [--drive 14] [--url http://127.0.0.1:8000]
Use train/validation drives only (the test drives are kept for the final evaluation).
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np
import pandas as pd


def post(url, body=b''):
    req = urllib.request.Request(url, data=body, method='POST')
    return json.load(urllib.request.urlopen(req))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--drive', default='14', help='comma2k19 drive number, train/validation only')
    ap.add_argument('--url', default='http://127.0.0.1:8000')
    ap.add_argument('--every', type=int, default=50, help='print every n-th frame')
    args = ap.parse_args()

    try:
        print('health:', json.load(urllib.request.urlopen(args.url + '/health')))
    except (urllib.error.URLError, ConnectionError):
        raise SystemExit(f'no API at {args.url}: start it first (see deploy/api/app.py)')

    idx = pd.read_csv(os.path.join(args.data_root, 'processed_data', 'master_index_cv.csv'))
    set_id = f'Training_Comma_2k19_{args.drive}'
    d = idx[idx.set_id == set_id].sort_values('frame_id')
    if d.empty:
        raise SystemExit(f'{set_id} not found among the train/validation drives')
    raw_dir = os.path.join(args.data_root, 'Comma_2k19_Driving_Dataset', 'Comma_2k19_Driving_Dataset', 'Training',
                           f'Comma_2k19_{args.drive}')
    true = dict(zip(d.frame_id, d.speed))

    sid = post(args.url + '/streams')['stream_id']
    preds, ms = [], []

    def show(ps):
        for p in ps:
            preds.append(p)
            if p['frame'] % args.every == 0:
                t = true[p['frame']]
                print(f"frame {p['frame']:4d}   predicted {p['speed_kmh']:6.1f}   true {t:6.1f}   "
                      f"error {p['speed_kmh'] - t:+5.1f} km/h")

    print(f'streaming {len(d)} frames of {set_id} ...')
    for r in d.itertuples():
        with open(os.path.join(raw_dir, r.filename[len(set_id) + 1:]), 'rb') as fh:
            body = fh.read()
        t0 = time.perf_counter()
        res = post(f'{args.url}/streams/{sid}/frames', body)
        ms.append((time.perf_counter() - t0) * 1000)
        show(res['predictions'])
    show(post(f'{args.url}/streams/{sid}/end')['predictions'])

    err = np.array([p['speed_kmh'] - true[p['frame']] for p in preds])
    print(f'\n{len(preds)} frames   RMSE {np.sqrt(np.mean(err ** 2)):.2f} km/h   '
          f'request time median {np.median(ms):.1f} ms, p99 {np.percentile(ms, 99):.1f} ms')


if __name__ == '__main__':
    main()
