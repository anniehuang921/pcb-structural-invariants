import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from model import build_model, contrast_bank, diagnostics, fit_statistics, score, sparse_rows
from run_deeppcb import candidates, evaluate, load_manifest
from run_mvtec import bootstrap, component_stats, rank_threshold


class ProtocolTests(unittest.TestCase):
    def test_sparse_rules_rank_and_null_gain(self):
        bank = contrast_bank(4)
        self.assertEqual(len(bank), 414)
        self.assertTrue(np.allclose(bank.sum(1), 0))
        self.assertTrue(np.allclose(np.linalg.norm(bank, axis=1), 1))
        rows = sparse_rows(np.eye(9), 4, True, True)
        self.assertEqual(np.linalg.matrix_rank(rows), 3)
        self.assertTrue((rows[:, 4] >= 0.5).all())
        self.assertTrue((np.count_nonzero(rows, axis=1) <= 4).all())
        self.assertGreaterEqual(np.count_nonzero(np.any(rows != 0, axis=0)), 4)
        rng = np.random.default_rng(17)
        images = rng.random((4, 21, 24)).astype(np.float32)
        model = build_model(fit_statistics(images, 4, 1), "sparse", 4)
        for group in diagnostics(model):
            self.assertTrue(np.allclose(np.asarray(group["rows"]) @ group["null_basis"], 0))

    def test_native_map_and_paired_zero(self):
        rng = np.random.default_rng(17)
        images = rng.random((4, 21, 24)).astype(np.float32)
        model = build_model(fit_statistics(images, 4, 1), "dense", 4)
        field = score(images[0], model)
        self.assertEqual(field.shape, (19, 22))
        self.assertTrue(np.allclose(field, score(images[0] + 0.125, model), atol=3e-6))
        self.assertFalse(score(images[0], model, images[0]).any())

    def test_threshold_and_component_roi(self):
        threshold, rank = rank_threshold([2] * 19)
        self.assertEqual((threshold, rank), (2, 19))
        with self.assertRaises(ValueError):
            rank_threshold([0] * 18)
        mask = np.zeros((10, 10), bool)
        mask[0, 0] = mask[1, 1] = mask[1, 2] = True
        hits = np.zeros((8, 8), bool)
        hits[0, 0] = True
        self.assertEqual(component_stats(mask, hits), [
            {"id": 1, "area": 3, "roi_area": 2, "hit_pixels": 1, "hit": True}
        ])
        normals = np.asarray([[0, 0], [1, 1], [0, 1]])
        self.assertEqual(bootstrap(normals, normals), [0.0, 0.0])

    def test_box_pairing_and_role_leakage(self):
        field = np.zeros((6, 6))
        field[2:4, 2:4] = 1
        detected = candidates(field, 1)
        self.assertEqual(detected, {(3, 3, 5, 5): 1})
        results = evaluate([(1, 0, (3, 3, 5, 5)), (0.9, 0, (3, 3, 5, 5))],
                           {0: [((3, 3, 5, 5), 4)]}, 0.5)
        self.assertEqual(results["ap"], 1)
        self.assertEqual(results["curve"][-1]["unmatched_candidates_per_image"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            Image.new("L", (6, 6)).save(path / "template.png")
            rows = "role,group,template,image,annotation\nfit,board,template.png,,\ntest,board,template.png,,\n"
            (path / "pairs.csv").write_text(rows)
            with self.assertRaisesRegex(ValueError, "Group split leakage"):
                load_manifest(path / "pairs.csv")


if __name__ == "__main__":
    unittest.main()
