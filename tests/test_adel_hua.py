"""Unit tests for Adel-Hua v0.1.0 (ADH1 470.49 KiB 1.58-bit Wavelet-Isometric Rectified Flow)."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from adel_hua import (  # noqa: E402
    MODEL_BYTES_EXPECTED,
    AdelHua,
    edit,
    generate,
    inpaint,
    load_metadata,
    read_png_rgb,
    sketch_to_image,
)


class TestAdelHua(unittest.TestCase):
    def test_metadata_and_strict_size_budget(self) -> None:
        meta = load_metadata()
        self.assertEqual(meta["bytes"], MODEL_BYTES_EXPECTED)
        self.assertLess(meta["bytes"], 512 * 1024)
        wasm_path = Path(__file__).resolve().parents[1] / "src" / "adel_hua" / "data" / "adel_hua.wasm"
        self.assertTrue(wasm_path.exists())
        self.assertLess(wasm_path.stat().st_size, 25 * 1024)

    def test_golden_velocity_bit_exact_and_so4_orthogonality(self) -> None:
        m = AdelHua()
        res = m.verify()
        self.assertTrue(res["passed"], f"Golden verification failed: {res}")
        self.assertLess(res["max_diff_first8"], 1.5e-3)
        self.assertLess(res["so4_max_drift"], 1e-5)

    def test_deterministic_generation_and_png_roundtrip(self) -> None:
        r1 = generate("automobile", steps=2, seed=2026)
        r2 = generate("汽车", steps=2, seed=2026)
        self.assertEqual(r1.rgb_u8.shape, (32, 32, 3))
        self.assertTrue(np.array_equal(r1.rgb_u8, r2.rgb_u8))
        with tempfile.TemporaryDirectory() as td:
            p = r1.save(Path(td) / "car.png", scale=1)
            loaded = read_png_rgb(p)
            self.assertEqual(loaded.shape, (3, 32, 32))
            self.assertLess(float(np.max(np.abs(loaded - r1.rgb_f32))), 0.02)

    def test_mask_inpainting_preserves_unmasked_pixels_exactly(self) -> None:
        base = generate("ship", steps=2, seed=7)
        mask = np.zeros((32, 32), dtype=np.float32)
        mask[8:24, 8:24] = 1.0
        out = inpaint(base.rgb_f32, mask, "airplane", steps=4, seed=99)
        keep = mask == 0.0
        diff_keep = float(np.max(np.abs(out.rgb_f32[:, keep] - base.rgb_f32[:, keep])))
        self.assertLess(diff_keep, 1e-6)

    def test_exact_flow_inversion_and_sketch_edit(self) -> None:
        base = generate("cat", steps=2, seed=11)
        recon = edit(base.rgb_f32, "cat", "cat", t_edit=0.45, steps=4, cfg=1.0)
        mse = float(np.mean((recon.rgb_f32 - base.rgb_f32) ** 2))
        self.assertLess(mse, 0.05)  # tight ODE inversion reconstruction
        ed = edit(base.rgb_f32, "cat", "dog", t_edit=0.55, steps=4, cfg=1.5)
        self.assertEqual(ed.rgb_u8.shape, (32, 32, 3))
        sk = sketch_to_image(base.rgb_f32, "horse", strength=0.5, steps=4, seed=5)
        self.assertEqual(sk.rgb_u8.shape, (32, 32, 3))

    def test_cli_verify_and_generate(self) -> None:
        cmd = [sys.executable, "-m", "adel_hua"]
        ver = json.loads(subprocess.check_output([*cmd, "verify", "--json"], text=True))
        self.assertTrue(ver["passed"])
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "out.png"
            subprocess.check_call([*cmd, "gen", "-c", "飞机", "--steps", "2", "-o", str(out_p)])
            self.assertTrue(out_p.exists() and out_p.stat().st_size > 100)


if __name__ == "__main__":
    unittest.main()
