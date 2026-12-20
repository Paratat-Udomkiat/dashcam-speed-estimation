"""The two deployed architectures, loaded from their CV fold-0 checkpoints.

  td  top-down ConvNeXt-Tiny, 17 RGB top-down frames  -> input N x 51 x 192 x 96
  fg  front-view ConvNeXt-Nano, 10-channel grey stack -> input N x 10 x 144 x 256
Both output speed / 100 (km/h), shape N x 1.
"""
import os
import sys

import timm
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from topdown_utils import get_convnext_tiny_topdown  # noqa: E402

INPUT_SHAPE = {'td': (51, 192, 96), 'fg': (10, 144, 256)}
CKPT = {'td': ('ckpt_CV_ConvNeXt_TopDown17S_fold0_latest.pth', 'model_state_dict'),
        'fg': ('ckpt_CV_FGN15_fold0_latest.pth', 'model')}


def build(view, data_root):
    if view == 'td':
        model = get_convnext_tiny_topdown(num_frames=17)
    else:
        model = timm.create_model('convnext_nano.in12k_ft_in1k', pretrained=False, in_chans=10, num_classes=1)
    name, key = CKPT[view]
    model.load_state_dict(torch.load(os.path.join(data_root, 'outputs', name), map_location='cpu')[key])
    return model.eval()
