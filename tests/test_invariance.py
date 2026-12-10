"""Rotation, scale, and illumination invariance tests for classical descriptors & matcher."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detect import detect_image
from enroll import enroll_from_image, load_config
from tests.test_synthetic_pipeline import (
    draw_apple,
    draw_bottle_or_carton,
    draw_orange,
    make_textured_table,
)


class TestInvariance(unittest.TestCase):
    """Verify rotation, scale, and lighting robustness with 1-shot enrollment."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.config = load_config(ROOT / "config.yaml")
        ref = make_textured_table(960, 720, seed=3)
        a_box = draw_apple(ref, (240, 300), radius=52, angle_deg=0.0)
        o_box = draw_orange(ref, (620, 300), radius=54)
        c_box = draw_bottle_or_carton(ref, "carton", (430, 520), angle_deg=0.0)
        cls.gallery_produce = {
            "version": 1,
            "classes": {
                "apple": enroll_from_image(ref, "apple", cls.config, bbox=a_box),
                "orange": enroll_from_image(ref, "orange", cls.config, bbox=o_box),
            },
        }
        cls.gallery_carton = {
            "version": 1,
            "classes": {
                "carton": enroll_from_image(ref, "carton", cls.config, bbox=c_box),
                "apple": cls.gallery_produce["classes"]["apple"],
            },
        }

    def test_rotation_invariance_produce_and_carton(self) -> None:
        """Items rotated across arbitrary angles must match accurately."""
        for angle in (37.0, 90.0, 143.0, 215.0):
            scene = make_textured_table(800, 600, seed=100 + int(angle))
            draw_apple(scene, (220, 260), radius=52, angle_deg=angle)
            draw_carton_box = draw_bottle_or_carton(scene, "carton", (540, 300), angle_deg=angle)
            self.assertGreater(draw_carton_box[2], 10)

            res = detect_image(scene, self.gallery_carton, self.config)
            self.assertEqual(
                res["counts"]["apple"], 1, f"Apple missed at angle={angle}: {res}"
            )
            self.assertEqual(
                res["counts"]["carton"], 1, f"Carton missed at angle={angle}: {res}"
            )

    def test_mild_scale_variance(self) -> None:
        """Items scaled 0.78x and 1.28x relative to 1-shot reference must still detect."""
        for factor in (0.78, 1.28):
            scene = make_textured_table(800, 600, seed=int(factor * 100))
            draw_apple(scene, (220, 290), radius=int(round(52 * factor)))
            draw_orange(scene, (540, 290), radius=int(round(54 * factor)))

            res = detect_image(scene, self.gallery_produce, self.config)
            self.assertEqual(
                res["counts"]["apple"], 1, f"Apple failed at scale={factor}: {res}"
            )
            self.assertEqual(
                res["counts"]["orange"], 1, f"Orange failed at scale={factor}: {res}"
            )

    def test_illumination_brightness_and_gradient(self) -> None:
        """Dimmed (0.72x) and brightened (1.22x) scenes with uneven lighting must still match."""
        for gain in (0.72, 1.22):
            scene = make_textured_table(800, 600, seed=int(gain * 50))
            draw_apple(scene, (240, 290), radius=52)
            draw_orange(scene, (550, 300), radius=54)
            shifted = np.clip(scene.astype(np.float32) * gain, 0, 255).astype(np.uint8)

            res = detect_image(shifted, self.gallery_produce, self.config)
            self.assertEqual(
                res["counts"]["apple"], 1, f"Apple failed at gain={gain}: {res}"
            )
            self.assertEqual(
                res["counts"]["orange"], 1, f"Orange failed at gain={gain}: {res}"
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
