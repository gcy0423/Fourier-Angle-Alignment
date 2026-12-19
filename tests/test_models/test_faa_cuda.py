"""Regression tests for the FAA inference backend. No dataset required."""
import sys
import unittest
from pathlib import Path

import torch
from mmcv import Config

from mmrotate.models import build_detector
from mmrotate.models.necks.faa_cuda import FAAFusionCUDA, FAAHeadCUDA
from mmrotate.models.necks.faafusion import FAAFusion
from mmrotate.models.roi_heads.bbox_heads.faa_head import FAAHead

CONFIGS = Path(__file__).resolve().parents[2] / 'configs' / 'faa'
BASE = 'oriented_rcnn_r50_fpn_1x_dota_le90_faa'
HEAD = dict(in_channels=256, fc_out_channels=1024, roi_feat_size=7,
            num_classes=15, reg_class_agnostic=True)


def exact(a, b):
    torch.testing.assert_close(a, b, rtol=0, atol=0)


class TestFAACompatibility(unittest.TestCase):
    def test_faa_configs(self):
        for path in sorted(CONFIGS.glob('*.py')):
            with self.subTest(config=path.name):
                cfg = Config.fromfile(str(path))
                head_only = path.stem.endswith('_faahead')
                neck = 'FPN' if head_only else 'FAAFusionFPNCUDA'
                self.assertEqual(cfg.model.neck.type, neck)
                self.assertEqual(cfg.model.roi_head.bbox_head.type, 'FAAHeadCUDA')
        alias = Config.fromfile(str(CONFIGS / (BASE + '_cuda.py')))
        base = Config.fromfile(str(CONFIGS / (BASE + '.py')))
        self.assertEqual(alias.model, base.model)

    def test_config_and_checkpoint(self):
        cfg = Config.fromfile(str(CONFIGS / (BASE + '.py')))
        cfg.model.backbone.init_cfg = None
        fast = build_detector(cfg.model)
        cfg.model.neck.type = 'FAAFusionFPN'
        cfg.model.roi_head.bbox_head.type = 'FAAHead'
        original = build_detector(cfg.model)
        self.assertIs(type(original.neck.fam_modules[2]), FAAFusion)
        self.assertIs(type(original.roi_head.bbox_head), FAAHead)
        self.assertIsInstance(fast.neck.fam_modules[2], FAAFusionCUDA)
        self.assertIsInstance(fast.roi_head.bbox_head, FAAHeadCUDA)
        fast.load_state_dict(original.state_dict(), strict=True)
        exact(original.state_dict(), fast.state_dict())
        original.load_state_dict(fast.state_dict(), strict=True)

    def test_cpu_fallback(self):
        original = FAAFusion(c_mid=2).eval()
        fast = FAAFusionCUDA(c_mid=2).eval()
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
        fast = FAAFusionCUDA(c_mid=64).cuda().eval()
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
    def test_dynamic_fusion(self):
        original = FAAFusion(c_mid=64, layer_scale_init_value=1.).cuda().eval()
        fast = FAAFusionCUDA(c_mid=64).cuda().eval()
        fast.load_state_dict(original.state_dict(), strict=True)
        aligned = []
        for module in (original, fast):
            module.recon.register_forward_pre_hook(
                lambda mod, inputs: aligned.append(inputs[0]))

        # Reuse one module, including width changes, a partial tile, an
        # odd-sized output, and the smallest possible valid 7x7 window.
        for h, w in [(200, 200), (144, 200), (200, 184), (39, 39),
                     (7, 7), (7, 38), (9, 11), (256, 256), (200, 200)]:
            with self.subTest(h=h, w=w):
                high = torch.randn(1, 256, (h + 1) // 2, (w + 1) // 2, device='cuda')
                low = torch.randn(1, 256, h, w, device='cuda')
                aligned.clear()
                exact(original(high, low), fast(high, low))
                self.assertIsNotNone(fast._table)
                self.assertEqual(fast._table[3], w)
                exact(aligned[0], aligned[1])
        with self.assertRaises(ValueError):
            fast.align(low[:, :64], high[:, :64])
        exact(original.state_dict(), fast.state_dict())
        fast.load_state_dict(original.state_dict(), strict=True)
        self.assertIsNone(fast._table)
        exact(original(low, low), fast(low, low))

    @torch.no_grad()
    def test_head(self):
        original = FAAHead(**HEAD).cuda().eval()
        fast = FAAHeadCUDA(**HEAD).cuda().eval()
        fast.load_state_dict(original.state_dict(), strict=True)
        for n in (1, 33, 2000):
            x = torch.randn(n, 256, 7, 7, device='cuda')
            x[0].zero_()
            exact(original(x), fast(x))
            self.assertIsNotNone(fast._table)


if __name__ == '__main__':
    unittest.main()
