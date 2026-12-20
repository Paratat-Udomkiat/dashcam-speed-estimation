"""HTTP API for real-time dashcam speed estimation.

  POST   /streams                    start a stream, returns {"stream_id": ...}
  POST   /streams/{id}/frames        one camera frame (JPEG/PNG body, frames in order at 20 fps);
                                     returns the predictions that became ready (the speed of frame t
                                     arrives with frame t+8, 0.4 s later)
  POST   /streams/{id}/end           predict the remaining frames and close the stream
  GET    /health                     model files loaded, open streams

Run (from the repository root, after deploy/export_onnx.py and deploy/quantize_int8.py):
  py -3.10 -m uvicorn deploy.api.app:app --port 8000
Environment: ONNX_DIR (default deploy/onnx), ORT_THREADS (default: ONNX Runtime default), MAX_STREAMS (default 16)
"""
import os
import time
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Request

from .predictor import BIAS, LOOKAHEAD, WINDOW, Models, Stream

ONNX_DIR = os.environ.get('ONNX_DIR', os.path.join(os.path.dirname(__file__), '..', 'onnx'))
THREADS = int(os.environ.get('ORT_THREADS') or 0) or None
MAX_STREAMS = int(os.environ.get('MAX_STREAMS', '16'))

app = FastAPI(title='Dashcam speed estimation', version='1.0')
models = None  # loaded on first use, so the app can be imported (and tested) without the model files
streams = {}


def get_models():
    global models
    if models is None:
        models = Models(ONNX_DIR, THREADS)
    return models


def get_stream(stream_id):
    s = streams.get(stream_id)
    if s is None:
        raise HTTPException(404, 'unknown stream_id')
    return s


@app.get('/health')
def health():
    found = all(os.path.exists(os.path.join(ONNX_DIR, f)) for f in ('td_int8_dynamic.onnx', 'fg.onnx'))
    if models is None and not found:
        raise HTTPException(503, f'model files not found in {ONNX_DIR}')
    return {'status': 'ok', 'models_loaded': models is not None, 'open_streams': len(streams), 'lookahead_frames': LOOKAHEAD,
            'smoothing_window': WINDOW, 'bias_kmh': BIAS}


@app.post('/streams')
def open_stream():
    if len(streams) >= MAX_STREAMS:
        raise HTTPException(429, 'too many open streams')
    stream_id = uuid.uuid4().hex
    streams[stream_id] = Stream(get_models())
    return {'stream_id': stream_id}


@app.post('/streams/{stream_id}/frames')
async def push_frame(stream_id: str, request: Request):
    s = get_stream(stream_id)
    bgr = cv2.imdecode(np.frombuffer(await request.body(), np.uint8), cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(400, 'body is not a JPEG/PNG image')
    if bgr.shape[:2] != (874, 1164):
        raise HTTPException(422, f'expected a 1164 x 874 comma2k19 frame, got {bgr.shape[1]} x {bgr.shape[0]}')
    t0 = time.perf_counter()
    out = s.push(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return {'frame_received': s.n - 1, 'predictions': out, 'compute_ms': (time.perf_counter() - t0) * 1000}


@app.post('/streams/{stream_id}/end')
def end_stream(stream_id: str):
    s = get_stream(stream_id)
    out = s.end()
    del streams[stream_id]
    return {'frames': s.n, 'predictions': out}
