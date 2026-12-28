"""Regression checks for local split isolation and reproducible resume."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import local


class LocalTests(unittest.TestCase):
    def test_split(self):
        rows, _ = local.records()
        fit, val = local.select(rows, False)
        self.assertEqual((len(fit), len(val)), (4868, 696))
        self.assertFalse({r["digest"] for r in fit} & {r["digest"] for r in val})
        self.assertEqual(list(map(len, local.select(rows, True))), [19, 19])

    def test_plan(self):
        import sys

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(local, "LOCAL", Path(temp)),
            patch.object(sys, "argv", ["local", "plan", "--pilot"]),
        ):
            (Path(temp) / "pause").touch()
            local.main()
            self.assertFalse((Path(temp) / "dino252-pilot").exists())
            local.main()
            for job in ("vae", "dino252"):
                run = Path(temp) / (job + "-pilot")
                self.assertTrue((run / "best.pt").exists())
                self.assertEqual(
                    local.json.loads((run / "status.json").read_text())["status"],
                    "complete",
                )

    def test_feature_cache(self):
        from .feature_cache import SHAPE, FrozenCache

        with tempfile.TemporaryDirectory() as tmp:
            data = torch.randn(3, 2, *SHAPE[1:])
            rows = [{"digest": "a" * 64}, {"digest": "b" * 64}]
            cache = FrozenCache(Path(tmp), "test", "cpu", 2, lambda part: data)
            cache(rows)
            torch.testing.assert_close(cache(rows[::-1]), data.flip(1), atol=0, rtol=0)
            self.assertEqual(cache.hits, 2)
            next(cache.folder.glob("*.bin")).write_bytes(b"broken")
            torch.testing.assert_close(cache(rows), data)
            self.assertEqual(cache.misses, 4)

    def test_compact(self):
        from .compact import SmallVAE, sparse_ssim_loss

        torch.set_num_threads(6)
        x = torch.rand(2, 3, 252, 252)
        net = SmallVAE()
        y, kl = net(x)
        self.assertEqual(x.shape, y.shape)
        loss = sparse_ssim_loss(x, y, torch.ones_like(x[:, :1])) + 0.001 * kl
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in net.parameters()))

    def test_resume(self):
        args = SimpleNamespace(
            job="vae",
            pilot=True,
            steps=1,
            epochs=2,
            batch=8,
            threads=6,
            device="auto",
            resume=False,
        )
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)

            def load(folder):
                return torch.load(
                    root / folder / "vae-pilot/last.pt", weights_only=True
                )

            with patch.object(local, "LOCAL", root / "split"):
                local.run(args)
                self.assertEqual(load("split")["state"]["step"], 1)
                args.resume = True
                args.steps = None
                local.run(args)
            with patch.object(local, "LOCAL", root / "full"):
                args.resume = False
                local.run(args)
            a, b = load("split"), load("full")
            self.assertEqual(a["state"]["history"], b["state"]["history"])
            for k, v in a["model"].items():
                torch.testing.assert_close(v, b["model"][k], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
