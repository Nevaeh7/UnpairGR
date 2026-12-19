"""Small CPU checks. No dataset downloads or saved IDs are needed."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from build_missing_indices import (
    MASK_SEED,
    ROUTES,
    active_catalog,
    load_manifest,
    partition,
    unique_ids,
    visible_split,
)
from index.models.uma_gr import UMAGRTokenizer
from index.trainer_umagr import UMAGRTrainer
from train_missing import run


class MissingModalityTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.features = {"text": rng.normal(size=(64, 8)), "image": rng.normal(size=(64, 4))}

    def test_partitions(self):
        for n in (9416, 13839, 6250):
            for mode in ("TO", "IO", "Random"):
                for ratio in (25, 50, 75, 100):
                    m = partition(n, mode, ratio)
                    routes = m["catalog"]
                    self.assertEqual(np.count_nonzero(routes), round(n * ratio / 100))
                    if mode != "Random":
                        self.assertFalse(np.any(routes == (2 if mode == "TO" else 1)))
                    ids = [m["diagnostic"]]
                    for phase in ("train", "valid"):
                        for code, name in enumerate(ROUTES):
                            rows = m[phase + "_" + name]
                            self.assertTrue(np.all(routes[rows] == code))
                            ids.append(rows)
                    np.testing.assert_array_equal(np.sort(np.concatenate(ids)), np.arange(n))
        games = partition(13839, "Random", 75)
        self.assertEqual(np.bincount(games["catalog"]).tolist(), [3460, 5180, 5199])

    def test_fixed_manifest(self):
        path = self.root / "games_ot_r50_seed2026.manifest.json"
        data = {
            "dataset": "Games",
            "missing_mode": "text_only",
            "missing_ratio": 50,
            "seed": 2026,
            "total_items": 64,
            "selected_count": 32,
            "assignment_counts": {"full": 32, "text": 32, "image": 0},
            "assignments": {str(i): "text" if i % 2 else "full" for i in range(64)},
        }
        path.write_text(json.dumps(data))
        assignment = load_manifest(self.root, "Games", "OT", 50, 2026)
        split = partition(64, "TO", 50, assignments=assignment)
        np.testing.assert_array_equal(split["catalog"], np.arange(64) % 2)
        data["assignments"]["1"] = "image"
        path.write_text(json.dumps(data))
        with self.assertRaises(ValueError):
            load_manifest(self.root, "Games", "OT", 50, 2026)

    def fit_small(self, features, split, path):
        torch.manual_seed(19)
        args = Namespace(
            lr=1e-3,
            learner="AdamW",
            weight_decay=0.01,
            epochs=2,
            eval_step=1,
            device="cpu",
            ckpt_dir=str(path),
            seed=19,
            warmup_ratio=0.05,
            max_grad_norm=1.0,
            batch_size=24,
            catalog_size=64,
            alpha=1.0,
            beta=0.5,
            lambda_align=0.1,
        )
        model = UMAGRTokenizer(
            8,
            4,
            shared_dim=8,
            trunk_layers=1,
            trunk_heads=2,
            num_emb_list=[8] * 4,
            kmeans_init=False,
            lambda_usage=0.02,
            lambda_consistency=0.1,
        )
        trainer = UMAGRTrainer(args, model)
        train = visible_split(features, split, "train")
        valid = visible_split(features, split, "valid")
        if not np.any(split["catalog"] == 0):
            self.assertNotIn("pair", train)
            self.assertNotIn("pair", valid)

            def reject_pairs(*args, **kwargs):
                raise AssertionError("A paired forward pass used an unavailable view")

            model._paired_consensus_representation = reject_pairs
        selected = trainer.fit(
            train.get("pair"), train.get("image"), train.get("text"), validation=valid
        )
        self.assertTrue(np.isfinite(selected[1]))
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        raw, codes = active_catalog(model, features, split["catalog"], "cpu")
        self.assertEqual(len(np.unique(codes, axis=0)), 64)
        return model.state_dict(), selected, raw, codes

    def test_withheld_features_cannot_change_training_or_ids(self):
        for mode, ratio in [
            ("TO", 100),
            ("IO", 100),
            ("Random", 100),
            ("Random", 50),
            ("Random", 75),
        ]:
            with self.subTest(mode=mode, ratio=ratio):
                split = partition(64, mode, ratio)
                hidden = {k: v.copy() for k, v in self.features.items()}
                hidden["text"][split["catalog"] == 2] = np.nan
                hidden["image"][split["catalog"] == 1] = np.nan
                a = self.fit_small(self.features, split, self.root / "original")
                b = self.fit_small(hidden, split, self.root / "changed")
                self.assertEqual(a[1], b[1])
                for k, v in a[0].items():
                    self.assertTrue(torch.equal(v, b[0][k]), k)
                for x, y in zip(a[2:], b[2:], strict=True):
                    np.testing.assert_array_equal(x, y)

    def test_residual_gradients(self):
        torch.manual_seed(1)
        model = UMAGRTokenizer(
            8,
            4,
            shared_dim=8,
            trunk_layers=1,
            trunk_heads=2,
            num_emb_list=[8] * 4,
            kmeans_init=False,
        )
        x = torch.randn(3, 8, requires_grad=True)
        quantized, _, _, distances = model.shared_codebook(x, use_sk=False)
        grad = torch.autograd.grad(quantized.sum(), x, retain_graph=True)[0]
        torch.testing.assert_close(grad, torch.ones_like(x))
        # Late residual distances must also provide an encoder gradient.
        late = torch.autograd.grad(distances[:, -1].sum(), x)[0]
        self.assertGreater(float(late.norm()), 0)

    def test_general_trainer_accepts_paired_or_single_view(self):
        for mode, ratio in [("Random", 0), ("TO", 100), ("IO", 100)]:
            with self.subTest(mode=mode, ratio=ratio):
                streams = visible_split(self.features, partition(64, mode, ratio), "train")
                args = Namespace(
                    lr=1e-3,
                    learner="AdamW",
                    weight_decay=0.01,
                    epochs=1,
                    eval_step=1,
                    device="cpu",
                    ckpt_dir=str(self.root / mode),
                    warmup_ratio=0.05,
                    max_grad_norm=1.0,
                    batch_size=24,
                    num_workers=0,
                    fuse_mode="consensus",
                    alpha=1.0,
                    beta=0.5,
                    lambda_align=0.1,
                )
                model = UMAGRTokenizer(
                    8,
                    4,
                    shared_dim=8,
                    trunk_layers=1,
                    trunk_heads=2,
                    num_emb_list=[8] * 4,
                    kmeans_init=False,
                    sk_epsilons=[0.0] * 4,
                )
                trainer = UMAGRTrainer(args, model)
                loss, collision = trainer.fit(
                    streams.get("pair"), streams.get("image"), streams.get("text")
                )
                self.assertTrue(np.isfinite([loss, collision]).all())
                self.assertTrue((self.root / mode / trainer.best_ckpt).exists())

    def test_suffix(self):
        original = np.array([[12, 7, 3, 9], [12, 7, 3, 9], [12, 7, 3, 10]])
        self.assertEqual(unique_ids(original)[:, -1].tolist(), [9, 10, 11])
        repeated = np.zeros((9, 4), dtype=int)
        resolved = unique_ids(repeated, k=4)
        self.assertFalse(resolved[:, :2].any())
        self.assertEqual(len(np.unique(resolved, axis=0)), 9)

    def test_scratch_recommender(self):
        folder = self.root / "Games"
        folder.mkdir()
        for name, suffix in [("text", "llama-td"), ("image", "ViT-L-14")]:
            np.save(folder / f"Games.emb-{suffix}.npy", self.features[name])
        interactions = {"0": [1, 4, 7, 8, 16], "1": [3, 11, 26, 37, 58]}
        (folder / "Games.inter.json").write_text(json.dumps(interactions))
        args = Namespace(
            data_root=self.root,
            out_base=self.root / "output",
            seed=2026,
            mask_seed=MASK_SEED,
            manifest_root=None,
            tokenizer_epochs=2,
            epochs=2,
            build=True,
            train=True,
            evaluate=True,
        )
        result = run(args, "Games", "Random", 100, torch.device("cpu"))
        path = Path(result["result_path"]).parent
        self.assertIsNone(json.loads((path / "gr_config.json").read_text())["pretraining"])
        self.assertEqual(json.loads((path / "observations.json").read_text())["catalog"]["pair"], 0)
        with np.load(path / "predictions.npz") as pred:
            self.assertEqual(pred["target"].tolist(), [16, 58])
            self.assertEqual(pred["top20"].shape, (2, 20))
        args.build = args.train = False
        self.assertEqual(result, run(args, "Games", "Random", 100, torch.device("cpu")))


if __name__ == "__main__":
    unittest.main()
