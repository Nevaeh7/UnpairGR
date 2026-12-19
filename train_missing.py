"""Run a matched observation condition from frozen features to test rankings."""

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from build_missing_indices import MASK_SEED, build
from index import recommender
from index.device_utils import get_preferred_device


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data"))
    parser.add_argument("--out-base", type=Path, default=Path("outputs/missing_modality"))
    parser.add_argument("--manifest-root", type=Path)
    datasets = ["Arts", "Games", "Instruments"]
    parser.add_argument("--datasets", nargs="+", choices=datasets, default=datasets)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["TO", "IO", "Random", "OT", "OI"],
        default=["TO", "IO", "Random"],
    )
    parser.add_argument(
        "--ratios", nargs="+", type=int, choices=[25, 50, 75, 100], default=[25, 50, 75, 100]
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--mask-seed", type=int, default=MASK_SEED)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tokenizer-epochs", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=200)
    for stage in ("build", "train", "evaluate"):
        parser.add_argument("--" + stage, type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    if min(args.epochs, args.tokenizer_epochs) <= 0:
        parser.error("Epoch counts must be positive")
    if not (args.build or args.train or args.evaluate) or (
        args.build and args.evaluate and not args.train
    ):
        parser.error(
            "Select at least one stage. A new catalog requires a new recommender before evaluation."
        )
    return args


def read_sequences(path, n):
    users = json.loads(path.read_text())
    # Preserve the user indices of the standard contiguous-ID export even
    # when the JSON keys have been serialized in lexicographic order.
    keys = list(map(str, range(len(users))))
    if set(keys) != set(users):
        keys = list(users)
    sequences = [list(map(int, users[key])) for key in keys]
    if not sequences or not all(len(s) >= 3 and min(s) >= 0 and max(s) < n for s in sequences):
        raise ValueError("Expected chronological sequences with at least three in-catalog items")
    if not any(len(s) > 3 for s in sequences):
        raise ValueError("No training examples after reserving validation and test interactions")
    return sequences


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(args, dataset, mode, ratio, device):
    root = args.out_base / dataset / f"{mode.lower()}_r{ratio}_seed{args.seed}"
    logging.getLogger(__name__).info("%s, Missing %d%% (%s), output %s", dataset, ratio, mode, root)
    metadata = root / "observations.json"
    if args.build:
        if root.exists() and any(root.iterdir()):
            raise FileExistsError(f"Choose a new OUT_BASE or use RUN_BUILD=0 to reuse {root}")
        report = build(args, dataset, mode, ratio, root, device)
        report["catalog_sha256"] = digest(root / "catalog.npz")
        report["masks_sha256"] = digest(root / "masks.npz")
        metadata.write_text(json.dumps(report, indent=2))
        logging.getLogger(__name__).info("Tokenizer splits %s", report["counts"])
    if not (args.train or args.evaluate):
        return
    report = json.loads(metadata.read_text())
    setting = (dataset, mode, ratio, args.seed, args.mask_seed)
    if tuple(report[k] for k in ("dataset", "mode", "ratio", "seed", "mask_seed")) != setting:
        raise ValueError("This directory belongs to a different observation condition")
    if (
        digest(root / "catalog.npz") != report["catalog_sha256"]
        or digest(root / "masks.npz") != report["masks_sha256"]
    ):
        raise ValueError("Saved catalog or observation assignments changed")
    with np.load(root / "catalog.npz", allow_pickle=False) as catalog:
        tokens = catalog["tokens"]
        changed = np.any(catalog["codes"] != catalog["raw"], axis=1)
    interactions = args.data_root / dataset / f"{dataset}.inter.json"
    sequences = read_sequences(interactions, len(tokens))
    if args.train:
        if (root / "rec_best.pt").exists():
            raise FileExistsError("Use RUN_TRAIN=0 for evaluation or train in a new OUT_BASE")
        recommender.train(root, args.seed, sequences, tokens, device, args.epochs)
        (root / "interactions.sha256").write_text(digest(interactions))
    if args.evaluate:
        if (root / "interactions.sha256").read_text() != digest(interactions):
            raise ValueError("The interaction sequences changed after training")
        result = recommender.evaluate_selected(root, sequences, tokens, changed, device)
        (root / "result.json").write_text(json.dumps(result, indent=2))
        metrics = result["mean_results"]
        return {
            "dataset": dataset,
            "condition": mode,
            "ratio": ratio,
            "hr10": metrics["hit@10"],
            "ndcg10": metrics["ndcg@10"],
            "result_path": str(root / "result.json"),
        }


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    device = get_preferred_device(args.device)
    if device.type == "mps":
        device = torch.device("cpu")
    rows = []
    for dataset in args.datasets:
        for label in args.modes:
            mode = {"OT": "TO", "OI": "IO"}.get(label, label)
            for ratio in args.ratios:
                rows.append(run(args, dataset, mode, ratio, device))
    if args.evaluate:
        output = args.out_base / "unpairgr_missing_results.csv"
        with output.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        print(output)


if __name__ == "__main__":
    main()
