"""Run a matched observation condition from frozen features to test rankings."""

import argparse
import csv
import hashlib
import json
import logging
from pathlib import Path

import numpy as np
import torch

from build_missing_indices import (
    ADDITIONAL_MASK_SEED,
    MASK_SEED,
    build,
    observation_split,
    single_view_beta,
)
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
        "--ratios", nargs="+", type=int, choices=[0, 25, 50, 75, 100], default=[25, 50, 75, 100]
    )
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--protocol", choices=["paper", "additional"], default="paper")
    parser.add_argument("--mask-seed", type=int)
    parser.add_argument("--fusion-temperature", type=float, default=0.3)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tokenizer-epochs", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=200)
    for stage in ("build", "train", "evaluate"):
        parser.add_argument("--" + stage, type=int, choices=[0, 1], default=1)
    args = parser.parse_args()
    if args.mask_seed is None:
        args.mask_seed = MASK_SEED if args.protocol == "paper" else ADDITIONAL_MASK_SEED
    if not np.isfinite(args.fusion_temperature) or args.fusion_temperature <= 0:
        parser.error("Fusion temperature must be finite and positive")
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
    root = args.out_base / args.protocol / dataset / f"{mode.lower()}_r{ratio}_seed{args.seed}"
    include_eos = args.protocol == "additional"
    logging.getLogger(__name__).info("%s, %s, ratio %d%%, output %s", dataset, mode, ratio, root)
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
    if (
        report["protocol"] != args.protocol
        or report["fusion_temperature"] != args.fusion_temperature
    ):
        raise ValueError("The saved tokenizer uses a different protocol or temperature")
    setting = (dataset, mode, ratio, args.seed, args.mask_seed)
    if tuple(report[k] for k in ("dataset", "mode", "ratio", "seed", "mask_seed")) != setting:
        raise ValueError("This directory belongs to a different observation condition")
    # With fully observed inputs the single-view loss is inactive.
    expected_beta = single_view_beta(dataset, args.protocol)
    if ratio > 0 and report["beta"] != expected_beta:
        raise ValueError(
            f"Saved tokenizer used beta={report['beta']}, but {args.protocol} on {dataset} "
            f"requires beta={expected_beta}. Rebuild with RUN_BUILD=1 in a fresh OUT_BASE."
        )
    if (
        digest(root / "catalog.npz") != report["catalog_sha256"]
        or digest(root / "masks.npz") != report["masks_sha256"]
    ):
        raise ValueError("Saved catalog or observation assignments changed")
    with np.load(root / "catalog.npz", allow_pickle=False) as catalog:
        tokens = catalog["tokens"]
        changed = np.any(catalog["codes"] != catalog["raw"], axis=1)
    if not args.build:
        source = "manifest" if args.manifest_root is not None else "sampled"
        if report["assignment_source"] != source:
            raise ValueError("Reuse requires the same observation source and MANIFEST_ROOT setting")
        expected = observation_split(args, dataset, mode, ratio, len(tokens))
        with np.load(root / "masks.npz", allow_pickle=False) as stored:
            if any(not np.array_equal(stored[k], v) for k, v in expected.items()):
                raise ValueError("Requested item assignments differ from the saved catalog")
    interactions = args.data_root / dataset / f"{dataset}.inter.json"
    sequences = read_sequences(interactions, len(tokens))
    if args.train:
        if (root / "rec_best.pt").exists():
            raise FileExistsError("Use RUN_TRAIN=0 for evaluation or train in a new OUT_BASE")
        recommender.train(
            root, args.seed, sequences, tokens, device, args.epochs, include_eos=include_eos
        )
        (root / "interactions.sha256").write_text(digest(interactions))
    if args.evaluate:
        if (root / "interactions.sha256").read_text() != digest(interactions):
            raise ValueError("The interaction sequences changed after training")
        result = recommender.evaluate_selected(
            root, sequences, tokens, changed, device, include_eos=include_eos
        )
        (root / "result.json").write_text(json.dumps(result, indent=2))
        return {"result_path": str(root / "result.json"), **result}


def write_summary(base):
    # Rebuild the grid from completed conditions, including earlier invocations.
    rows = []
    for path in sorted(base.glob("*/*/*/result.json")):
        meta = json.loads((path.parent / "observations.json").read_text())
        metrics = json.loads(path.read_text())["mean_results"]
        rows.append(
            {
                "protocol": meta["protocol"],
                "seed": meta["seed"],
                "mask_seed": meta["mask_seed"],
                "fusion_temperature": meta["fusion_temperature"],
                "beta": meta["beta"],
                "dataset": meta["dataset"],
                "condition": meta["mode"],
                "ratio": meta["ratio"],
                "hr10": metrics["hit@10"],
                "ndcg10": metrics["ndcg@10"],
                "result_path": str(path),
            }
        )
    output = base / "unpairgr_missing_results.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    return output


def main():
    args = parse_args()
    logging.basicConfig(level=logging.INFO)
    device = get_preferred_device(args.device)
    if device.type == "mps":
        device = torch.device("cpu")
    for dataset in args.datasets:
        for ratio in dict.fromkeys(args.ratios):
            modes = [{"OT": "TO", "OI": "IO"}.get(label, label) for label in args.modes]
            for mode in dict.fromkeys(modes if ratio else ["Full"]):
                run(args, dataset, mode, ratio, device)
    if args.evaluate:
        print(write_summary(args.out_base))


if __name__ == "__main__":
    main()
