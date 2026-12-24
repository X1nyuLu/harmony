"""CPU tests: python scripts/diagnostics/test_harmonet_seam_loss.py."""
from pathlib import Path
import sys
import unittest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from models import build_model
from models.harmonet import HarmoNet
from regression_eval import HARMONET_VARIANTS


class SeamLossTests(unittest.TestCase):
    def setUp(self):
        # The loss itself only needs these three attributes.
        self.model = HarmoNet.__new__(HarmoNet)
        torch.nn.Module.__init__(self.model)
        self.model.seq_len = 32
        self.model.patch_size = 16
        self.model.seam_loss_weight = .1
        self.model.slope_loss_weight = 0.0
        self.target = torch.zeros(2, 32)
        self.mask = torch.ones(2, 32, dtype=torch.bool)

    def test_known_seam_and_gradient(self):
        pred = torch.zeros(2, 32)
        pred[:, 16:] = 1
        pred.requires_grad_()
        loss = self.model._loss(pred, self.target, self.mask)
        self.assertAlmostEqual(loss.detach().item(), .6, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())

    def test_real_target_step_not_penalized(self):
        self.target[:, 16:] = 1
        self.assertEqual(self.model._loss(self.target, self.target, self.mask).item(), 0)

    def test_missing_endpoint_and_empty_mask(self):
        pred = torch.zeros(2, 32)
        pred[:, 16] = 1
        self.mask[:, 15] = False
        self.assertAlmostEqual(self.model._loss(pred, self.target, self.mask).item(), 1/31, places=6)
        self.mask[:, 16] = False
        self.assertEqual(self.model._loss(pred, self.target, self.mask).item(), 0)
        self.mask[:] = False
        self.assertEqual(self.model._loss(pred, self.target, self.mask).item(), 0)

    def test_zero_weight_legacy_loss(self):
        self.model.seam_loss_weight = 0
        pred = torch.rand(2, 32)
        expected = (pred-self.target).square().mean()
        torch.testing.assert_close(self.model._loss(pred, self.target, self.mask), expected)

    def test_factory_and_checkpoint_identity(self):
        old = build_model("harmonet_graph_crossattn_all_heavy_nodes")
        new = build_model("harmonet_graph_crossattn_all_heavy_nodes_seam")
        self.assertEqual(old.seam_loss_weight, 0)
        self.assertEqual(new.seam_loss_weight, .1)
        self.assertEqual(old.state_dict().keys(), new.state_dict().keys())
        self.assertEqual(int(new.harmonet_variant_code), 31)
        self.assertEqual(HARMONET_VARIANTS[31][0], "harmonet_graph_crossattn_all_heavy_nodes_seam")

    def test_slope_factory(self):
        model = build_model("harmonet_graph_crossattn_all_heavy_nodes_slope")
        self.assertEqual(model.seam_loss_weight, 0)
        self.assertEqual(model.slope_loss_weight, .1)
        self.assertEqual(int(model.harmonet_variant_code), 32)
        self.assertEqual(HARMONET_VARIANTS[32][0], "harmonet_graph_crossattn_all_heavy_nodes_slope")

    def test_interior_slope_and_gradient(self):
        self.model.seam_loss_weight = 0
        self.model.slope_loss_weight = .1
        pred = torch.zeros(2, 32)
        pred[:, 8] = 1  # Two interior differences, neither at a seam.
        pred.requires_grad_()
        loss = self.model._loss(pred, self.target, self.mask)
        self.assertAlmostEqual(loss.detach().item(), 1/32 + .1*2/31, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertEqual(self.model._loss(pred, pred, self.mask).item(), 0)
        self.mask[:, 8] = False
        self.assertEqual(self.model._loss(pred, self.target, self.mask).item(), 0)
        self.mask[:] = False
        self.assertEqual(self.model._loss(pred, self.target, self.mask).item(), 0)


if __name__ == "__main__":
    unittest.main()
