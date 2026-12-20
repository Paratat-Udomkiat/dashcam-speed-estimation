"""Web demo: play a dashcam drive in the browser while the speed API predicts it frame by frame.

One process serves the page, the drive's frames (from the local dataset) and the API itself at /api, so the
page sends every frame to exactly the same service as deploy/api (no CORS, one command).
Only fold 0 validation drives are offered: the deployed fold 0 models never trained on them.

Usage (from the repository root, after deploy/export_onnx.py and deploy/quantize_int8.py):
  py -3.10 deploy/demo_web.py --data-root "../final_Project" [--port 8001]
then open http://127.0.0.1:8001
"""
import argparse
import os
import sys

import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
from deploy.api.app import app as api_app  # noqa: E402


def build(data_root):
    idx = pd.read_csv(os.path.join(data_root, 'processed_data', 'master_index_cv.csv'))
    # The deployed models are the fold 0 checkpoints: offer only fold 0 validation drives, which they never trained on
    # (other train drives would look better than real; the test drives are kept for the final evaluation)
    idx = idx[idx.cv_fold == 0].sort_values(['set_id', 'frame_id'])
    raw_dir = os.path.join(data_root, 'Comma_2k19_Driving_Dataset', 'Comma_2k19_Driving_Dataset', 'Training')
    drives = {s.rsplit('_', 1)[1]: g for s, g in idx.groupby('set_id')}

    demo = FastAPI(title='Dashcam speed demo')
    demo.mount('/api', api_app)

    def drive(n):
        g = drives.get(n)
        if g is None:
            raise HTTPException(404, 'unknown drive (fold 0 validation drives only)')
        return g

    @demo.get('/')
    def page():
        return FileResponse(os.path.join(HERE, 'demo_web', 'index.html'))

    @demo.get('/drives')
    def list_drives():
        return [{'drive': n, 'mean_kmh': round(float(g.speed.mean()), 1), 'min_kmh': round(float(g.speed.min()), 1),
                 'max_kmh': round(float(g.speed.max()), 1), 'frames': len(g)}
                for n, g in sorted(drives.items(), key=lambda kv: int(kv[0]))]

    @demo.get('/drives/{n}/speeds')
    def speeds(n: str):
        return drive(n).speed.round(3).tolist()

    @demo.get('/drives/{n}/frames/{i}')
    def frame(n: str, i: int):
        g = drive(n)
        if not 0 <= i < len(g):
            raise HTTPException(404, 'frame out of range')
        r = g.iloc[i]
        return FileResponse(os.path.join(raw_dir, f'Comma_2k19_{n}', r.filename[len(r.set_id) + 1:]),
                            media_type='image/jpeg')

    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--port', type=int, default=8001)
    args = ap.parse_args()
    print(f'open http://127.0.0.1:{args.port}')
    uvicorn.run(build(args.data_root), host='127.0.0.1', port=args.port, log_level='warning')


if __name__ == '__main__':
    main()
