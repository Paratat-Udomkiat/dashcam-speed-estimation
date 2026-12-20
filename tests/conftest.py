import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


class FakeModels:
    """Stands in for the ONNX sessions: returns fixed speeds and records every input stack."""

    def __init__(self, td=50.0, fg=50.0):
        self.td_speed, self.fg_speed = td, fg
        self.calls = []

    def predict(self, td_stack, fg_stack):
        self.calls.append((td_stack, fg_stack))
        td = self.td_speed(len(self.calls) - 1) if callable(self.td_speed) else self.td_speed
        fg = self.fg_speed(len(self.calls) - 1) if callable(self.fg_speed) else self.fg_speed
        return td, fg


def index_views(i):
    """Views whose every pixel equals the frame index, so a stack shows which frames it was built from."""
    return np.full((3, 192, 96), i, np.float32), np.full((144, 256), i, np.float32)


@pytest.fixture
def fake_models():
    return FakeModels()
