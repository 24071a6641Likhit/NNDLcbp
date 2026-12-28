"""Comprehensive unit and regression tests for pipeline.exp."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from .cache import TimedFrozenCache
from .calibration import conformal_high_threshold, decide
from .config import LossConfig, ScoringConfig, dino_arch_preset, get_experiment_preset
from .data import (
    compute_image_weights,
    epoch_indices_and_stats,
    load_known_manifests,
    patch_coverage_mask,
    verify_known_split_integrity,
)
from .losses import compute_dinomaly_loss
from .metrics import compute_region_aupro_and_pixel_metrics
from .models import ConfigurableDino, MidVAE, build_trainable_model
from .scoring import aggregate_valid_scores, mask_normalized_smooth, project_mask_roundtrip, score_maps
from .tiling import compute_scaled_tile_boxes, compute_tile_boxes
from .trainer import run_experiment


class ExperimentTests(unittest.TestCase):
    def test_split_isolation_and_integrity(self):
        info = verify_known_split_integrity()
        self.assertEqual(info["roles"], {"fit": 4868, "validation": 696, "calibration": 1392, "test": 2478})
        self.assertEqual(info["total"], 9434)
        self.assertEqual(len(info["cal_under_99"]), 14)
        with self.assertRaises(PermissionError):
            load_known_manifests(("calibration",))
        with self.assertRaises(PermissionError):
            load_known_manifests(("test",))

    def test_deterministic_sqrt_sampler_and_weights(self):
        rows, _ = load_known_manifests(("fit", "validation"))
        fit = [r for r in rows if r["role"] == "fit"]
        idx1, st1 = epoch_indices_and_stats(fit, epoch=0, seed=42, sampler="sqrt_balanced")
        idx2, st2 = epoch_indices_and_stats(fit, epoch=0, seed=42, sampler="sqrt_balanced")
        self.assertEqual(idx1, idx2)
        self.assertEqual(st1["total_draws"], 4868)
        self.assertEqual(st1, st2)
        # Underrepresented class (metal_plate=38) should be drawn more than 38 times
        self.assertGreater(st1["per_class_draws"]["metal_plate"], 38)
        self.assertEqual(st1["per_class_unique"]["metal_plate"], 38)
        # Overrepresented class (pcb1=633) should be drawn fewer than 633 times
        self.assertLess(st1["per_class_draws"]["pcb1"], 633)
        # Natural sampler keeps exact 4868 unique draws
        idx_n, st_n = epoch_indices_and_stats(fit, epoch=0, seed=42, sampler="natural")
        self.assertEqual(len(idx_n), 4868)
        self.assertEqual(st_n["total_unique"], 4868)
        self.assertEqual(st_n["total_repeats"], 0)
        # Inverse-sqrt weights mean = 1.0
        w = compute_image_weights(fit, "inv_sqrt")
        self.assertAlmostEqual(sum(w.values()) / len(w), 1.0, places=6)

    def test_mask_geometry_and_visa_binarization(self):
        # VisA pcb3-like box: (0, 75, 392, 241) on 392x392
        row = {"id": "t", "target": [392, 392], "box": [0, 75, 392, 241]}
        cov = patch_coverage_mask(row, size=252)
        self.assertEqual(cov.shape, (18, 18))
        # Top/bottom rows must be strictly 0
        self.assertTrue((cov[0] == 0.0).all())
        self.assertTrue((cov[-1] == 0.0).all())
        # Middle rows must be strictly 1
        self.assertTrue((cov[8] == 1.0).all())
        # Round-trip VisA mask with max value = 3 (must NOT disappear under 127 threshold!)
        orig = np.zeros((960, 1562), dtype=np.uint8)
        orig[300:460, 500:700] = 3
        rt = project_mask_roundtrip(orig, row["box"], row["target"], work_size=252)
        bin_orig = (orig > 0)
        bin_rt = (rt > 0)
        iou = (bin_orig & bin_rt).sum() / max(1, (bin_orig | bin_rt).sum())
        self.assertGreater(iou, 0.78)  # 4 chained OpenCV INTER_NEAREST hops (no threshold erasure)
        # Also verify linear map projection has near-zero center shift
        from .scoring import project_map_to_original

        m252 = cv2.resize(
            cv2.resize((orig > 0).astype(np.float32)[300:460, 500:700], (100, 100)),
            (10, 10),
        )
        full_m = np.zeros((252, 252), dtype=np.float32)
        canvas = np.zeros((392, 392), dtype=np.float32)
        canvas[75:316, :] = cv2.resize((orig > 0).astype(np.float32), (392, 241), interpolation=cv2.INTER_AREA)
        m18 = cv2.resize(canvas, (18, 18), interpolation=cv2.INTER_AREA)
        proj = project_map_to_original(m18, row["box"], row["target"], 1562, 960)
        self.assertEqual(proj.shape, (960, 1562))
        ys_o, xs_o = np.where(orig > 0)
        ys_p, xs_p = np.where(proj >= proj.max() * 0.5)
        self.assertLess(abs(float(ys_o.mean()) - float(ys_p.mean())), 25.0)
        self.assertLess(abs(float(xs_o.mean()) - float(xs_p.mean())), 25.0)

    def test_all_valid_equivalence_and_padding_invariance(self):
        torch.manual_seed(0)
        en = [torch.randn(2, 16, 18, 18), torch.randn(2, 16, 18, 18)]
        de = [torch.randn(2, 16, 18, 18, requires_grad=True), torch.randn(2, 16, 18, 18, requires_grad=True)]
        ones = torch.ones(2, 18, 18)
        # Equivalence to original flattened cosine when all valid
        l_ref = sum((1 - F.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)).mean() for a, b in zip(en, de)) / 2
        l_pad, _, _ = compute_dinomaly_loss(en, de, ones, LossConfig(padding_aware=True, mining="original"), is_train=False)
        torch.testing.assert_close(l_ref, l_pad, atol=1e-6, rtol=1e-6)

        # Padded-only perturbation invariance (loss AND gradient!)
        cov = torch.ones(2, 18, 18)
        cov[:, :3, :] = 0.0
        cov[:, -3:, :] = 0.0
        de1 = [d.detach().clone().requires_grad_(True) for d in de]
        de2 = [d.detach().clone() for d in de]
        for d in de2:
            d[:, :, :3, :] += 999.0
            d[:, :, -3:, :] -= 555.0
        de2 = [d.requires_grad_(True) for d in de2]
        en2 = [e.detach().clone() for e in en]
        for e in en2:
            e[:, :, :3, :] -= 123.0
        cfg = LossConfig(padding_aware=True, mining="gradual_per_image")
        loss1, _, _ = compute_dinomaly_loss(en, de1, cov, cfg, global_step=50, total_steps=100, is_train=True)
        loss2, _, _ = compute_dinomaly_loss(en2, de2, cov, cfg, global_step=50, total_steps=100, is_train=True)
        torch.testing.assert_close(loss1, loss2, atol=1e-6, rtol=1e-6)
        loss1.backward()
        loss2.backward()
        for a, b in zip(de1, de2):
            self.assertEqual(float(a.grad[:, :, :3, :].abs().max()), 0.0)
            self.assertEqual(float(a.grad[:, :, -3:, :].abs().max()), 0.0)
            torch.testing.assert_close(a.grad[:, :, 3:-3, :], b.grad[:, :, 3:-3, :], atol=1e-6, rtol=1e-6)

        # Reject empty mask safely
        with self.assertRaises(ValueError):
            compute_dinomaly_loss(en, de, torch.zeros(2, 18, 18), cfg, is_train=False)

    def test_mining_cutoff_ties_and_val_no_hooks(self):
        # All equal distances -> ties keep all valid patches as hard (grad weight 1.0)
        en = [torch.ones(2, 4, 4, 4)]
        de = [torch.zeros(2, 4, 4, 4, requires_grad=True)]
        # Make image 0 have 1 valid patch, image 1 have 4 valid patches
        cov = torch.zeros(2, 4, 4)
        cov[0, 1, 1] = 1.0
        cov[1, :2, :2] = 1.0
        cfg = LossConfig(padding_aware=True, mining="gradual_per_image", mining_max_p=0.85, mining_ramp_frac=0.35)
        loss, _, info = compute_dinomaly_loss(en, de, cov, cfg, global_step=100, total_steps=100, is_train=True)
        # All valid patches tie at max distance 1.0 -> selected_frac == 1.0
        self.assertAlmostEqual(info["selected_frac"], 1.0, places=5)
        self.assertGreater(loss.item(), 0.99)
        # Validation registers NO hooks on de
        de_val = [torch.randn(2, 4, 4, 4, requires_grad=True)]
        compute_dinomaly_loss(en, de_val, cov, cfg, global_step=100, total_steps=100, is_train=False)
        self.assertIsNone(de_val[0]._backward_hooks)

    def test_two_head_order_and_3x128_gradients(self):
        # Use a lightweight dummy encoder placeholder (not called in forward)
        mcfg = dino_arch_preset("3x128")
        net = ConfigurableDino(torch.nn.Identity(), mcfg)
        self.assertEqual(len(net.decoder), 3)
        feats = torch.randn(3, 2, 329, 384)
        en, de = net(feats)
        self.assertEqual(len(en), 2)
        self.assertEqual(len(de), 2)
        self.assertEqual(en[0].shape, (2, 384, 18, 18))
        # Verify en[0] == shallow (feats[1]), en[1] == deep (feats[2])
        expected_shallow = feats[1, :, 5:].transpose(1, 2).reshape(2, 384, 18, 18)
        expected_deep = feats[2, :, 5:].transpose(1, 2).reshape(2, 384, 18, 18)
        torch.testing.assert_close(en[0], expected_shallow)
        torch.testing.assert_close(en[1], expected_deep)
        # Check head 0 output matches ONLY block 0 (depends on blk0, NOT blk1/blk2)!
        loss_deep = de[1].sum()
        loss_deep.backward(retain_graph=True)
        self.assertIsNotNone(net.decoder[0].norm1.weight.grad)
        self.assertIsNone(net.decoder[1].norm1.weight.grad)
        self.assertIsNone(net.decoder[2].norm1.weight.grad)
        net.zero_grad(set_to_none=True)
        # Check shallow loss flows through ALL 3 blocks!
        de[0].sum().backward()
        for idx in range(3):
            g = net.decoder[idx].norm1.weight.grad
            self.assertIsNotNone(g)
            self.assertGreater(float(g.abs().sum()), 0.0)

    def test_midvae_shape_and_gradients(self):
        net = MidVAE()
        x = torch.rand(2, 3, 252, 252)
        y, kl = net(x)
        self.assertEqual(y.shape, (2, 3, 252, 252))
        self.assertTrue(torch.isfinite(kl))
        ((x - y).abs().mean() + 0.001 * kl).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None))

    def test_score_aggregation_and_no_padding_leak_smoothing(self):
        amap = np.zeros((18, 18), dtype=np.float32)
        cov = np.ones((18, 18), dtype=np.float32)
        cov[:4, :] = 0.0
        # Huge spike strictly in padding
        amap[:4, :] = 100.0
        amap[9, 9] = 0.5
        sm = mask_normalized_smooth(amap, cov, sigma=1.2)
        amap2 = amap.copy()
        amap2[:4, :] = -999.0
        sm2 = mask_normalized_smooth(amap2, cov, sigma=1.2)
        self.assertEqual(float(sm[:4, :].max()), 0.0)
        np.testing.assert_array_equal(sm, sm2)  # exact 0.0 padding leakage!
        self.assertAlmostEqual(aggregate_valid_scores(amap, cov, "max"), 0.5, places=6)
        self.assertAlmostEqual(aggregate_valid_scores(amap, cov, "top3"), 0.5 / 3.0, places=6)
        # top2pct on 14*18=252 valid patches -> ceil(5.04) = 6
        self.assertAlmostEqual(aggregate_valid_scores(amap, cov, "top2pct"), 0.5 / 6.0, places=6)
        _, s = score_maps(amap[None], np.zeros_like(amap[None]), cov[None], ScoringConfig(level_weights=(0.65, 0.35), agg="max", smooth_sigma=0.8))
        self.assertLess(float(s[0]), 0.5)

    def test_region_aupro_excludes_padding(self):
        amap = np.zeros((32, 32), dtype=np.float32)
        vm = np.ones((32, 32), dtype=np.float32)
        vm[:8, :] = 0.0
        amap[:8, :] = 999.0  # padding noise must be ignored
        gt = np.zeros((32, 32), dtype=np.uint8)
        gt[16:20, 16:20] = 255
        amap[16:20, 16:20] = 1.0
        res = compute_region_aupro_and_pixel_metrics([amap], [gt], [vm])
        self.assertAlmostEqual(res["pixel_auroc"], 1.0, places=4)
        self.assertAlmostEqual(res["aupro_30"], 1.0, places=3)
        self.assertAlmostEqual(res["aupro_05"], 1.0, places=3)

    def test_conformal_calibration_and_decisions(self):
        # 98 normals -> insufficient for 1% FPR (rank=ceil(99*0.99)=99 > 98)
        r98 = conformal_high_threshold(np.linspace(0, 1, 98), alpha=0.01)
        self.assertFalse(r98["finite"])
        self.assertIsNone(r98["high_threshold"])
        # 99 normals -> rank=ceil(100*0.99)=99 == 99 -> max value
        vals = np.arange(1, 100, dtype=np.float64)
        r99 = conformal_high_threshold(vals, alpha=0.01)
        self.assertTrue(r99["finite"])
        self.assertEqual(r99["rank_1based"], 99)
        self.assertEqual(r99["high_threshold"], 99.0)
        # Strict exceedance boundary
        self.assertEqual(decide(99.0, 99.0)[0], "review")
        self.assertEqual(decide(99.0001, 99.0)[0], "reject")
        self.assertEqual(decide(float("nan"), 99.0)[0], "review")
        self.assertEqual(decide(10.0, 99.0, low_threshold=99.0)[0], "review")  # invalid order

    def test_cache_integrity_and_corruption_recovery(self):
        from ..feature_cache import SHAPE

        with tempfile.TemporaryDirectory() as tmp:
            data = torch.randn(3, 2, *SHAPE[1:])
            rows = [{"digest": "a" * 64}, {"digest": "b" * 64}]
            calls = [0]

            def fn(part):
                calls[0] += 1
                return data

            c = TimedFrozenCache(Path(tmp), "k1", fn)
            c(rows)
            self.assertEqual(c.misses, 2)
            out = c(rows[::-1])
            torch.testing.assert_close(out, data.flip(1), atol=0, rtol=0)
            self.assertEqual(c.hits, 2)
            # Corrupt one file
            next(c.folder.glob("*.bin")).write_bytes(b"corrupt")
            c(rows)
            self.assertEqual(c.corrupt_recovered, 1)
            self.assertEqual(c.misses, 4)

    def test_pause_resume_equivalence_and_reject_incompatible(self):
        cfg = get_experiment_preset("vae_compact2")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            s_split = run_experiment(
                cfg,
                run_id="r",
                out_root=root / "split",
                fit_subset=19,
                val_subset=19,
                epochs_override=2,
                max_new_steps=1,
            )
            self.assertEqual(s_split["status"], "paused")
            self.assertEqual(s_split["step"], 1)
            # Incompatible resume must raise ValueError!
            bad_cfg = get_experiment_preset("vae_mid126")
            with self.assertRaises(ValueError):
                run_experiment(
                    bad_cfg,
                    run_id="r",
                    out_root=root / "split",
                    fit_subset=19,
                    val_subset=19,
                    epochs_override=2,
                    resume=True,
                )
            run_experiment(
                cfg,
                run_id="r",
                out_root=root / "split",
                fit_subset=19,
                val_subset=19,
                epochs_override=2,
                resume=True,
            )
            run_experiment(
                cfg,
                run_id="r",
                out_root=root / "full",
                fit_subset=19,
                val_subset=19,
                epochs_override=2,
            )
            a = torch.load(root / "split/r/last.pt", weights_only=False)
            b = torch.load(root / "full/r/last.pt", weights_only=False)
            ha = [{k: v for k, v in h.items() if k != "epoch_wall_s"} for h in a["state"]["history"]]
            hb = [{k: v for k, v in h.items() if k != "epoch_wall_s"} for h in b["state"]["history"]]
            self.assertEqual(ha, hb)
            for k in a["model"]:
                torch.testing.assert_close(a["model"][k], b["model"][k], atol=0, rtol=0)

    def test_tiling_full_coverage(self):
        for w, h in [(1404, 1070), (1562, 960), (1024, 1024), (252, 252)]:
            boxes = compute_scaled_tile_boxes(w, h, tile_crop=504, overlap=0.25)
            cov = np.zeros((h, w), dtype=np.int32)
            for x, y, bw, bh in boxes:
                self.assertTrue(0 <= x and 0 <= y and x + bw <= w and y + bh <= h)
                cov[y : y + bh, x : x + bw] += 1
            self.assertTrue((cov >= 1).all())
        b2 = compute_tile_boxes(600, 300, tile_size=252, overlap=0.2)
        self.assertGreater(len(b2), 2)


if __name__ == "__main__":
    unittest.main()
