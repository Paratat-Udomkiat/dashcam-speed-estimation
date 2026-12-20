import numpy as np
import pandas as pd
import pytest

from deploy.api.predictor import BIAS, FG_OFFSETS, LOOKAHEAD, TD_OFFSETS, WINDOW, Stream, to_views
from tests.conftest import FakeModels, index_views


def test_views_shapes_and_range():
    rgb = np.random.default_rng(0).integers(0, 256, (874, 1164, 3), dtype=np.uint8)
    td, fg = to_views(rgb)
    assert td.shape == (3, 192, 96) and td.dtype == np.float32
    assert fg.shape == (144, 256) and fg.dtype == np.float32
    assert 0 <= td.min() and td.max() <= 1 and 0 <= fg.min() and fg.max() <= 1


def test_grey_weights():
    rgb = np.zeros((874, 1164, 3), np.uint8)
    rgb[..., 0] = 255                                   # pure red
    _, fg = to_views(rgb)
    assert np.allclose(fg, 0.299, atol=1e-6)


def test_frame_t_is_ready_with_frame_t_plus_lookahead(fake_models):
    s = Stream(fake_models)
    for i in range(LOOKAHEAD):
        assert s.push(views=index_views(i)) == []
    out = s.push(views=index_views(LOOKAHEAD))
    assert [p['frame'] for p in out] == [0]


@pytest.mark.parametrize('n', [1, 5, 9, 30])
def test_every_frame_predicted_once_in_order(fake_models, n):
    s = Stream(fake_models)
    out = []
    for i in range(n):
        out += s.push(views=index_views(i))
    out += s.end()
    assert [p['frame'] for p in out] == list(range(n))


def test_windows_are_clamped_to_the_stream():
    n = 20
    m = FakeModels()
    s = Stream(m)
    for i in range(n):
        s.push(views=index_views(i))
    s.end()
    for t, (td_stack, fg_stack) in enumerate(m.calls):
        td_frames = td_stack[::3, 0, 0]                 # first channel of each 3-channel frame
        assert np.array_equal(td_frames, np.clip(t + TD_OFFSETS, 0, n - 1))
        grey = fg_stack[:5, 0, 0] * 0.25 + 0.45         # undo the (x - 0.45) / 0.25 normalisation
        assert np.allclose(grey, np.clip(t + FG_OFFSETS, 0, n - 1), atol=1e-4)


def test_old_frames_are_dropped(fake_models):
    s = Stream(fake_models)
    for i in range(500):
        s.push(views=index_views(i))
    assert len(s.td) <= -TD_OFFSETS.min() + LOOKAHEAD + 1


def test_smoothing_is_trailing_median_then_mean_minus_bias():
    rng = np.random.default_rng(1)
    speeds = rng.uniform(20, 120, 60)
    m = FakeModels(td=lambda k: speeds[k], fg=lambda k: speeds[k])   # td == fg -> raw == speed
    s = Stream(m)
    out = []
    for i in range(len(speeds)):
        out += s.push(views=index_views(i))
    out += s.end()
    raw = pd.Series(speeds)
    expected = raw.rolling(WINDOW, min_periods=1).median().rolling(WINDOW, min_periods=1).mean() - BIAS
    assert np.allclose([p['speed_kmh'] for p in out], expected.values)


def test_no_future_raw_values_used():
    """Changing a later model output must not change earlier speeds."""
    base = np.full(40, 60.0)
    spike = base.copy()
    spike[30] = 200.0

    def run(v):
        s = Stream(FakeModels(td=lambda k: v[k], fg=lambda k: v[k]))
        out = []
        for i in range(len(v)):
            out += s.push(views=index_views(i))
        return [p['speed_kmh'] for p in out + s.end()]

    a, b = run(base), run(spike)
    assert a[:30] == b[:30]


def test_blend_uses_front_view_at_low_speed():
    s = Stream(FakeModels(td=100.0, fg=0.0))
    out = []
    for i in range(10):
        out += s.push(views=index_views(i))
    raw = out[0]['raw_kmh']
    w = 1 / (1 + np.exp(-0.2 * (0.0 - 16)))
    assert raw == pytest.approx(w * 0.5 * 100.0)
    assert raw < 5.0
