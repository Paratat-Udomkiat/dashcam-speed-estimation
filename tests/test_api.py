import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from deploy.api import app as app_module
from deploy.api.predictor import LOOKAHEAD
from tests.conftest import FakeModels


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(app_module, 'models', FakeModels(td=80.0, fg=80.0))
    monkeypatch.setattr(app_module, 'streams', {})
    return TestClient(app_module.app)


def jpeg(w=1164, h=874):
    ok, buf = cv2.imencode('.jpg', np.full((h, w, 3), 128, np.uint8))
    assert ok
    return buf.tobytes()


def test_health(client):
    r = client.get('/health')
    assert r.status_code == 200 and r.json()['lookahead_frames'] == LOOKAHEAD


def test_health_without_models(monkeypatch, tmp_path):
    monkeypatch.setattr(app_module, 'models', None)
    monkeypatch.setattr(app_module, 'ONNX_DIR', str(tmp_path))
    assert TestClient(app_module.app).get('/health').status_code == 503


def test_stream_round_trip(client):
    sid = client.post('/streams').json()['stream_id']
    frames = []
    for i in range(12):
        r = client.post(f'/streams/{sid}/frames', content=jpeg())
        assert r.status_code == 200 and r.json()['frame_received'] == i
        frames += r.json()['predictions']
    assert [p['frame'] for p in frames] == list(range(12 - LOOKAHEAD))
    r = client.post(f'/streams/{sid}/end')
    frames += r.json()['predictions']
    assert r.json()['frames'] == 12
    assert [p['frame'] for p in frames] == list(range(12))
    assert client.post(f'/streams/{sid}/end').status_code == 404       # stream closed


def test_unknown_stream(client):
    assert client.post('/streams/nope/frames', content=jpeg()).status_code == 404


def test_bad_image(client):
    sid = client.post('/streams').json()['stream_id']
    assert client.post(f'/streams/{sid}/frames', content=b'not an image').status_code == 400
    assert client.post(f'/streams/{sid}/frames', content=jpeg(640, 480)).status_code == 422


def test_stream_limit(client, monkeypatch):
    monkeypatch.setattr(app_module, 'MAX_STREAMS', 2)
    assert client.post('/streams').status_code == 200
    assert client.post('/streams').status_code == 200
    assert client.post('/streams').status_code == 429
