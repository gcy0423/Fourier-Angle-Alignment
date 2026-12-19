"""Regression tests for the optional FAA inference backend. No dataset required."""
import sys
import unittest
from pathlib import Path

import torch
from mmcv import Config

from mmrotate.models import build_detector
from mmrotate.models.necks.faa_cvpr_cuda_v8 import CVPRFusionV8, FAAHeadCVPRV8
from mmrotate.models.necks.faafusion import FAAFusion
from mmrotate.models.roi_heads.bbox_heads.faa_head import FAAHead

CONFIGS = Path(__file__).resolve().parents[2] / 'configs' / 'faa'
BASE = 'oriented_rcnn_r50_fpn_1x_dota_le90_faa'
HEAD = dict(in_channels=256, fc_out_channels=1024, roi_feat_size=7,
            num_classes=15, reg_class_agnostic=True)


def exact(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


def detector(name):
    cfg = Config.fromfile(str(CONFIGS / (name + '.py')))
    cfg.model.backbone.init_cfg = None
    return build_detector(cfg.model)


class TestFAACompatibility(unittest.TestCase):
    def test_config_and_checkpoint(self):
        original = detector(BASE)
        fast = detector(BASE + '_cuda')
        self.assertIsInstance(fast.neck.fam_modules[2], CVPRFusionV8)
        self.assertIsInstance(fast.roi_head.bbox_head, FAAHeadCVPRV8)
        fast.load_state_dict(original.state_dict(), strict=True)
        exact(original.state_dict(), fast.state_dict())
        original.load_state_dict(fast.state_dict(), strict=True)

    def test_cpu_fallback(self):
        original = FAAFusion(c_mid=2).eval()
        fast = CVPRFusionV8(c_mid=2).eval()
        fast.load_state_dict(original.state_dict(), strict=True)
        high, low = torch.randn(1, 256, 5, 5), torch.randn(1, 256, 10, 10)
        with torch.no_grad():
            exact(original(high, low), fast(high, low))
        self.assertIsNone(fast._table)


@unittest.skipUnless(sys.platform == 'linux' and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() == (8, 6),
                     'Requires Linux and an SM86 GPU')
class TestFAACUDA(unittest.TestCase):
    @torch.no_grad()
    def test_fusion(self):
        original = FAAFusion(c_mid=64).cuda().eval()
        fast = CVPRFusionV8(c_mid=64).cuda().eval()
        fast.load_state_dict(original.state_dict(), strict=True)
        # Also check before reconstruction so LayerScale cannot hide errors.
        aligned = []

        def capture(module, inputs):
            aligned.append(inputs[0])

        for module in (original, fast):
            module.recon.register_forward_pre_hook(capture)
        high = torch.randn(1, 256, 128, 128, device='cuda')
        low = torch.randn(1, 256, 256, 256, device='cuda')
        for _ in range(2):
            aligned.clear()
            exact(original(high, low), fast(high, low))
            self.assertIsNotNone(fast._table)
            exact(aligned[0], aligned[1])
            high.zero_()
            low.zero_()
        fast.load_state_dict(original.state_dict(), strict=True)
        self.assertIsNone(fast._table)

    @torch.no_grad()
    def test_head(self):
        original = FAAHead(**HEAD).cuda().eval()
        fast = FAAHeadCVPRV8(**HEAD).cuda().eval()
        fast.load_state_dict(original.state_dict(), strict=True)
        for n in (1, 33, 2000):
            x = torch.randn(n, 256, 7, 7, device='cuda')
            x[0].zero_()
            exact(original(x), fast(x))
            self.assertIsNotNone(fast._table)


if __name__ == '__main__':
    unittest.main()
