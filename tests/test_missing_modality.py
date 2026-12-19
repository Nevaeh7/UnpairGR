"""Small CPU checks. No dataset downloads or saved IDs are needed."""

import csv
import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from build_missing_indices import (
    ADDITIONAL_MASK_SEED,
    MASK_SEED,
    ROUTES,
    active_catalog,
    load_manifest,
    partition,
    single_view_beta,
    visible_split,
)
from check_visibility import compare
from index.models.uma_gr import UMAGRTokenizer
from index.recommender import encode
from index.semantic_ids import unique_ids
from index.trainer_umagr import UMAGRTrainer
from train_missing import run, write_summary


class MissingModalityTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        rng = np.random.default_rng(0)
        self.features = {"text": rng.normal(size=(64, 8)), "image": rng.normal(size=(64, 4))}

    def test_single_view_beta(self):
        for dataset in ("Arts", "Games", "Instruments"):
            self.assertEqual(single_view_beta(dataset, "paper"), 0.5)
            expected = 0.25 if dataset == "Instruments" else 0.5
            self.assertEqual(single_view_beta(dataset, "additional"), expected)

    def test_reject_old_instruments_paper_tokenizer(self):
        args = Namespace(
            out_base=self.root,
            protocol="paper",
            seed=2026,
            mask_seed=MASK_SEED,
            fusion_temperature=0.3,
            build=False,
            train=True,
            evaluate=False,
        )
        root = self.root / "paper" / "Instruments" / "random_r100_seed2026"
        root.mkdir(parents=True)
        metadata = {
            "dataset": "Instruments",
            "mode": "Random",
            "ratio": 100,
            "seed": args.seed,
            "protocol": args.protocol,
            "mask_seed": args.mask_seed,
            "fusion_temperature": args.fusion_temperature,
            "beta": 0.25,
        }
        (root / "observations.json").write_text(json.dumps(metadata))
        with self.assertRaisesRegex(ValueError, r"beta=0\.25.*beta=0\.5"):
            run(args, "Instruments", "Random", 100, torch.device("cpu"))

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
        games = partition(13839, "Random", 75, ADDITIONAL_MASK_SEED, protocol="additional")
        self.assertEqual(np.bincount(games["catalog"]).tolist(), [3460, 5180, 5199])

    def test_additional_zero_pair_splits(self):
        cases = [
            (9416, [4059, 3991, 451, 444, 471]),
            (13839, [5912, 5920, 657, 658, 692]),
            (6250, [2684, 2660, 298, 296, 312]),
        ]
        for n, expected in cases:
            split = partition(n, "Random", 100, ADDITIONAL_MASK_SEED, protocol="additional")
            names = ["train_text", "train_image", "valid_text", "valid_image", "diagnostic"]
            self.assertEqual([len(split[k]) for k in names], expected)
            self.assertEqual(len(split["train_pair"]) + len(split["valid_pair"]), 0)

    def test_fusion_temperature_and_nearest_code(self):
        model = UMAGRTokenizer(
            8,
            4,
            shared_dim=8,
            trunk_layers=1,
            trunk_heads=2,
            num_emb_list=[8] * 4,
            kmeans_init=False,
        )
        model.eval()
        distances = torch.arange(8, dtype=torch.float32).reshape(1, 1, 8).expand(3, 4, -1)
        equal = torch.zeros_like(distances)
        self.assertLess(float(model._reliability_from_distances(equal).max()), 1e-6)
        confidence = model._reliability_from_distances(distances)
        usage = model._usage_regularization([distances])
        consistency = model._consistency_loss(distances, equal, distances)
        model.fusion_temperature = 1.0
        self.assertTrue((model._reliability_from_distances(distances) < confidence).all())
        torch.testing.assert_close(model._usage_regularization([distances]), usage)
        torch.testing.assert_close(
            model._consistency_loss(distances, equal, distances), consistency
        )
        model.reliability_floor = 0.05
        torch.testing.assert_close(
            model._reliability_from_distances(equal), torch.full((3, 1), 0.05)
        )
        _, _, codes, dist = model.shared_codebook(torch.randn(3, 8))
        torch.testing.assert_close(codes, dist.argmin(-1))

    def test_target_length(self):
        tokens = torch.tensor([[2, 259, 516, 773], [3, 260, 517, 774]])
        batch = torch.tensor([[0, 1, 0, -1]])
        x, y = encode(batch, tokens)
        self.assertEqual(x.tolist(), [[2, 259, 516, 773, 0, 0, 0, 0]])
        self.assertEqual(y.tolist(), [[3, 260, 517, 774]])
        x, y = encode(batch, tokens, include_eos=True)
        self.assertEqual(int(x[0, 4]), 1)
        self.assertEqual(y.tolist(), [[3, 260, 517, 774, 1]])

    def test_full_t5_tokenization(self):
        from transformers import T5Tokenizer

        from collator import Collator, TestCollatorSave

        args = Namespace(id_length=4, only_train_response=False)
        tokenizer = T5Tokenizer.from_pretrained(
            Path(__file__).resolve().parents[1] / "config" / "ckpt",
            local_files_only=True,
            model_max_length=512,
        )
        tokenizer.add_tokens(sorted(f"<{c}_{j}>" for c in "abcd" for j in range(256)))
        target = "<a_0><b_57><c_168><d_255>"
        example = [{"input_ids": target * 2, "labels": target, "label": 0}]
        train = Collator(args, tokenizer)(example)
        test, _, _ = TestCollatorSave(args, tokenizer)(example)
        self.assertEqual(tuple(train["input_ids"].shape), (1, 8))
        self.assertEqual(tuple(train["labels"].shape), (1, 4))
        self.assertTrue(torch.equal(train["input_ids"], test["input_ids"]))

    def test_summary_retains_prior_conditions(self):
        for protocol, beta in [("paper", 0.5), ("additional", 0.25)]:
            root = self.root / protocol / "Instruments" / "random_r100_seed2026"
            root.mkdir(parents=True)
            info = {
                "protocol": protocol,
                "seed": 2026,
                "mask_seed": 2026,
                "fusion_temperature": 0.3,
                "dataset": "Instruments",
                "beta": beta,
                "mode": "Random",
                "ratio": 100,
            }
            (root / "observations.json").write_text(json.dumps(info))
            (root / "result.json").write_text(
                json.dumps({"mean_results": {"hit@10": 0.1, "ndcg@10": 0.05}})
            )
            summary = write_summary(self.root)
        with summary.open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 2)
        self.assertEqual(
            {row["protocol"]: float(row["beta"]) for row in rows},
            {"paper": 0.5, "additional": 0.25},
        )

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
        # Exhaust two suffix levels. The first position must remain unchanged.
        deep = unique_ids(np.zeros((17, 4), dtype=int), k=4)
        self.assertEqual(deep[-1].tolist(), [0, 1, 0, 0])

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
            protocol="paper",
            fusion_temperature=0.3,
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
        info = json.loads((path / "observations.json").read_text())
        model = UMAGRTokenizer(**info["tokenizer"])
        model.load_state_dict(
            torch.load(path / "tokenizer_best.pt", map_location="cpu", weights_only=True)["model"]
        )
        with np.load(path / "masks.npz") as saved:
            counts = compare(model.eval(), self.features, saved["catalog"], "cpu")
        self.assertEqual(counts["raw_ids_changed"], 0)
        self.assertEqual(counts["final_ids_changed"], 0)
        self.assertGreater(counts["two_view_reference_ids_changed"], 0)
        args.build = args.train = False
        self.assertEqual(result, run(args, "Games", "Random", 100, torch.device("cpu")))
        args.manifest_root = self.root
        with self.assertRaisesRegex(ValueError, "observation source"):
            run(args, "Games", "Random", 100, torch.device("cpu"))


if __name__ == "__main__":
    unittest.main()
