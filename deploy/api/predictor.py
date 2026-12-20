"""Real-time speed predictor for one dashcam stream (the single system from deploy/results/tradeoff_oof.csv).

Both model views are made from the same raw camera frame (comma2k19, 1164 x 874):
  top-down  perspective warp to 384 x 192, area-downsample to 96 x 192, RGB / 255     (src/precompute_topdown.py)
  front     resize to 256 x 192, keep the top 144 rows, grey = 0.299 R + 0.587 G + 0.114 B (src/precompute_fullimage.py,
            src/frontgray_utils.py)
Per output frame t:
  top-down  ConvNeXt-Tiny on frames t-8 .. t+8 (dynamic INT8 ONNX)
  front     ConvNeXt-Nano on frames t-4, t-2, t, t+2, t+4 (gap 2) as a 10-channel stack (fp32 ONNX)
  blend     w = 1 / (1 + exp(-0.2 (fg - 16)));  raw = (1 - w) fg + w (0.5 td + 0.5 fg)
  smoothing trailing median then trailing mean over the last 9 raw values (past only), minus BIAS
So the speed of frame t is known once frame t+8 has arrived: 8 frames = 0.4 s at 20 fps.
Frames outside the stream are clamped to the first / last frame, as in the training datasets.
"""
import os
from collections import deque

import cv2
import numpy as np
import onnxruntime as ort

TD_OFFSETS = np.arange(-8, 9)
FG_OFFSETS = 2 * np.array([-2, -1, 0, 1, 2])
LOOKAHEAD = int(TD_OFFSETS.max())                     # 8 frames
HISTORY = int(-TD_OFFSETS.min())                      # 8 frames
X0, K, WFG = 16, 0.2, 0.5
WINDOW = 9
BIAS = 0.534  # mean OOF error of this system before correction, 68 train+val drives (deploy/tradeoff_oof.py)

_SRC = np.array([[455, 480], [715, 480], [1164, 650], [0, 650]], dtype=np.float32)
_DST = np.array([[0, 0], [384, 0], [384, 192], [0, 192]], dtype=np.float32)
_M = cv2.getPerspectiveTransform(_SRC, _DST)


def to_views(rgb):
    """Raw RGB frame (874 x 1164 x 3, uint8) -> (top-down 3x192x96 float, front grey 144x256 float)."""
    td = cv2.warpPerspective(rgb, _M, (384, 192), flags=cv2.INTER_LINEAR)
    td = cv2.resize(td, (96, 192), interpolation=cv2.INTER_AREA)
    fg = cv2.resize(rgb, (256, 192), interpolation=cv2.INTER_AREA)[:144]
    return td_from_cache(td), fg_from_cache(fg)


def td_from_cache(td_uint8):
    return td_uint8.transpose(2, 0, 1).astype(np.float32) / 255.0


def fg_from_cache(fg_uint8):
    return (fg_uint8.astype(np.float32) / 255.0) @ np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _session(path, threads):
    opts = ort.SessionOptions()
    if threads:
        opts.intra_op_num_threads = threads
    # The two sessions run one after the other. With spinning on, the idle pool of one keeps spinning and takes
    # the cores from the other: measured 91 ms for td + fg alternating vs 21 ms with spinning off.
    opts.add_session_config_entry('session.intra_op.allow_spinning', '0')
    return ort.InferenceSession(path, opts, providers=['CPUExecutionProvider'])


class Models:
    """The two ONNX sessions, shared by every stream."""

    def __init__(self, onnx_dir, threads=None):
        self.td = _session(os.path.join(onnx_dir, 'td_int8_dynamic.onnx'), threads)
        self.fg = _session(os.path.join(onnx_dir, 'fg.onnx'), threads)

    def predict(self, td_stack, fg_stack):
        td = float(self.td.run(None, {'input': td_stack[None]})[0].ravel()[0]) * 100.0
        fg = float(self.fg.run(None, {'input': fg_stack[None]})[0].ravel()[0]) * 100.0
        return td, fg


class Stream:
    """Feed frames in order with push(); each call returns the predictions that became ready."""

    def __init__(self, models):
        self.models = models
        self.td, self.fg = deque(), deque()   # frames first_index .. last pushed
        self.first = 0                        # index of self.td[0]
        self.n = 0                            # frames pushed
        self.next_out = 0                     # next frame index to predict
        self.raw = deque(maxlen=WINDOW)
        self.med = deque(maxlen=WINDOW)

    def push(self, rgb=None, views=None):
        td, fg = views if views is not None else to_views(rgb)
        self.td.append(td)
        self.fg.append(fg)
        self.n += 1
        out = []
        while self.next_out + LOOKAHEAD < self.n:
            out.append(self._emit(self.next_out))
        return out

    def end(self):
        """Stream finished: predict the last frames with the future clamped to the last frame."""
        out = []
        while self.next_out < self.n:
            out.append(self._emit(self.next_out))
        return out

    def _frame(self, buf, i):
        i = min(max(i, 0), self.n - 1)
        return buf[i - self.first]

    def _emit(self, t):
        td_stack = np.concatenate([self._frame(self.td, t + o) for o in TD_OFFSETS], 0)
        x = np.stack([self._frame(self.fg, t + o) for o in FG_OFFSETS])
        fg_stack = np.concatenate([(x - 0.45) / 0.25, (x[1:] - x[:-1]) * 5.0, (x[-1:] - x[:1]) * 5.0], 0)
        td, fg = self.models.predict(td_stack, fg_stack)
        w = 1 / (1 + np.exp(-K * (fg - X0)))
        raw = (1 - w) * fg + w * ((1 - WFG) * td + WFG * fg)
        self.raw.append(raw)
        self.med.append(float(np.median(self.raw)))
        speed = float(np.mean(self.med)) - BIAS
        self.next_out += 1
        # keep only the frames future predictions can still reach
        while self.first < self.next_out - HISTORY:
            self.td.popleft()
            self.fg.popleft()
            self.first += 1
        return {'frame': t, 'speed_kmh': speed, 'raw_kmh': raw, 'td_kmh': td, 'fg_kmh': fg}
