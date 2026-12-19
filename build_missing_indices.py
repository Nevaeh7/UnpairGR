"""Fit one tokenizer and produce one active catalog per observation condition."""

import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch

from index.device_utils import set_seed
from index.models.uma_gr import UMAGRTokenizer
from index.semantic_ids import unique_ids
from index.trainer_umagr import UMAGRTrainer

ROUTES = ("pair", "text", "image")
MASK_SEED = 2026
ADDITIONAL_MASK_SEED = 20260929


def single_view_beta(dataset: str, protocol: str) -> float:
    """Weight of the text-only and image-only losses in Eq. 14."""
    return 0.25 if protocol == "additional" and dataset == "Instruments" else 0.5


def normalize_route(value: str) -> str:
    lowered = str(value).lower()
    if lowered in {"text", "text_only", "ot", "to"}:
        return "text"
    if lowered in {"image", "image_only", "oi", "io"}:
        return "image"
    if lowered in {"full", "paired", "both"}:
        return "full"
    raise ValueError(f"unknown route value: {value!r}")


def load_manifest(
    manifest_root: Path,
    dataset: str,
    mode: str,
    ratio: int,
    seed: int,
) -> dict:
    path = manifest_root / (f"{dataset.lower()}_{mode.lower()}_r{ratio}_seed{seed}.manifest.json")
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"manifest must be a JSON object: {path}")
    expected_mode = {
        "OT": "text_only",
        "OI": "image_only",
        "Random": "random_missing",
    }[mode]
    expected_metadata = {
        "dataset": dataset,
        "missing_mode": expected_mode,
        "missing_ratio": ratio,
        "seed": seed,
    }
    for field, expected in expected_metadata.items():
        if payload.get(field) != expected:
            raise ValueError(
                f"manifest metadata mismatch for {field}: "
                f"expected {expected!r}, got {payload.get(field)!r} ({path})"
            )
    raw_assignments = payload.get("assignments")
    if not isinstance(raw_assignments, dict) or not raw_assignments:
        raise ValueError(f"manifest assignments must be a non-empty object: {path}")
    assignments = {
        str(item_id): normalize_route(route) for item_id, route in raw_assignments.items()
    }
    allowed_routes = {
        "OT": {"full", "text"},
        "OI": {"full", "image"},
        "Random": {"full", "text", "image"},
    }[mode]
    unexpected_routes = set(assignments.values()) - allowed_routes
    if unexpected_routes:
        raise ValueError(f"unexpected routes {sorted(unexpected_routes)} in {path}")
    counts = route_counts(assignments)
    selected_count = counts["text"] + counts["image"]
    total_items = len(assignments)
    expected_selected = round(total_items * ratio / 100.0)
    if selected_count != expected_selected:
        raise ValueError(
            f"manifest ratio mismatch: expected {expected_selected} selected "
            f"items, got {selected_count} ({path})"
        )
    if payload.get("selected_count") != selected_count:
        raise ValueError(f"selected_count mismatch in {path}")
    if payload.get("total_items") != total_items:
        raise ValueError(f"total_items mismatch in {path}")
    if payload.get("assignment_counts") != counts:
        raise ValueError(f"assignment_counts mismatch in {path}")
    return assignments


def route_counts(assignments: dict[str, str]) -> dict[str, int]:
    counts = {"full": 0, "text": 0, "image": 0}
    for route in assignments.values():
        counts[route] = counts.get(route, 0) + 1
    return counts


def partition(n, mode, ratio, mask_seed=MASK_SEED, assignments=None, *, protocol="paper"):
    """Select items before fitting. Split the remaining pool by observation type."""
    if mode == "Full" and ratio == 0:
        mode = "Random"
    if mode not in ("TO", "IO", "Random") or not 0 <= ratio <= 100:
        raise ValueError("Expected TO, IO or Random and a percentage from 0 to 100")
    rng = np.random.default_rng(mask_seed)
    order = rng.permutation(n)
    nd = round(n * 0.05)
    diagnostic, pool = order[:nd], order[nd:]
    count = round(n * ratio / 100)
    if assignments is None:
        routes = rng.integers(1, 3, n, dtype=np.int64)
        if mode != "Random":
            routes.fill(1 if mode == "TO" else 2)
        if protocol == "paper":
            # Appendix A.1 samples round(r*N) distinct items from the whole catalog.
            selected = rng.choice(n, size=count, replace=False)
            paired = np.ones(n, dtype=bool)
            paired[selected] = False
            routes[paired] = 0
        elif protocol == "additional":
            # Matched supplemental comparisons fix counts within each split.
            held_count = round(nd * ratio / 100)
            routes[pool[: len(pool) - count + held_count]] = 0
            routes[diagnostic[: nd - held_count]] = 0
        else:
            raise ValueError("Unknown observation protocol")
    else:
        if set(assignments) != set(map(str, range(n))):
            raise ValueError("Manifest must cover every item ID exactly once")
        values = {"full": 0, "text": 1, "image": 2}
        routes = np.array([values[assignments[str(i)]] for i in range(n)])
    if np.count_nonzero(routes) != count:
        raise ValueError("Assignment count does not match the missingness ratio")
    split = {"catalog": routes, "diagnostic": diagnostic}
    for code, name in enumerate(ROUTES):
        ids = pool[routes[pool] == code]
        nv = max(1, round(len(ids) * 0.1)) if len(ids) > 1 else 0
        split["train_" + name] = ids[nv:]
        split["valid_" + name] = ids[:nv]
    return split


class VisibleRows:
    """A single route. For a unimodal group only one feature array is indexed."""

    def __init__(self, arrays, ids, route):
        self.views = {}
        for name, array in arrays.items():
            if route == "pair" or name == route:
                x = np.asarray(array[ids], dtype=np.float32)
                if not np.isfinite(x).all():
                    raise ValueError(f"Non-finite visible {name} features")
                rms = np.sqrt(np.mean(x * x, axis=1, keepdims=True))
                self.views[name] = torch.from_numpy(x / np.maximum(rms, 1e-8))
        self.route = route
        self.ids = ids

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, rows):
        if self.route == "pair":
            return {name: tensor[rows] for name, tensor in self.views.items()}
        return self.views[self.route][rows]


def visible_split(arrays, split, phase):
    return {
        route: VisibleRows(arrays, split[phase + "_" + route], route)
        for route in ROUTES
        if len(split[phase + "_" + route])
    }


@torch.no_grad()
def active_catalog(model, arrays, routes, device):
    """After selection, encode every item once using only its assigned input."""
    raw = np.empty((len(routes), len(model.num_emb_list)), dtype=np.int64)
    for code, route in enumerate(ROUTES):
        ids = np.flatnonzero(routes == code)
        for start in range(0, len(ids), 512):
            rows = ids[start : start + 512]
            data = VisibleRows(arrays, rows, route)
            views = {name + "_x": x.to(device) for name, x in data.views.items()}
            codes, _ = model.get_indices(**views, use_sk=False, fuse_mode="consensus")
            raw[rows] = codes.cpu().numpy()
    return raw, unique_ids(raw, model.num_emb_list[0])


def observation_split(args, dataset, mode, ratio, n):
    assignments = None
    if args.manifest_root is not None:
        if not ratio:
            raise ValueError("Full does not require a missing-modality manifest")
        label = {"TO": "OT", "IO": "OI", "Random": "Random"}[mode]
        assignments = load_manifest(args.manifest_root, dataset, label, ratio, args.seed)
    return partition(n, mode, ratio, args.mask_seed, assignments, protocol=args.protocol)


def feature_arrays(data_root, dataset):
    prefix = data_root / dataset / dataset
    arrays = {
        name: np.load(prefix.with_suffix(suffix), mmap_mode="r", allow_pickle=False)
        for name, suffix in [("text", ".emb-llama-td.npy"), ("image", ".emb-ViT-L-14.npy")]
    }
    n = len(arrays["text"])
    if any(a.ndim != 2 or len(a) != n for a in arrays.values()):
        raise ValueError("Expected aligned text and image matrices")
    return arrays


def build(args, dataset, mode, ratio, root, device):
    set_seed(args.seed)
    arrays = feature_arrays(args.data_root, dataset)
    n = len(arrays["text"])
    split = observation_split(args, dataset, mode, ratio, n)
    root.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(root / "masks.npz", **split)
    train = visible_split(arrays, split, "train")
    valid = visible_split(arrays, split, "valid")
    config = Namespace(
        lr=1e-4 if dataset == "Arts" else 5e-4,
        learner="AdamW",
        weight_decay=0.01,
        epochs=args.tokenizer_epochs,
        eval_step=10,
        device=str(device),
        ckpt_dir=str(root),
        seed=args.seed,
        warmup_ratio=0.05,
        max_grad_norm=1.0,
        batch_size=768,
        catalog_size=n,
        protocol=args.protocol,
        alpha=1.0,
        beta=single_view_beta(dataset, args.protocol),
        lambda_align=0.1,
    )
    model_args = {
        "text_in_dim": arrays["text"].shape[1],
        "image_in_dim": arrays["image"].shape[1],
        "shared_dim": 256,
        "trunk_layers": 3,
        "trunk_heads": 4,
        "num_emb_list": [256] * 4,
        "kmeans_init": False,
        "sk_epsilons": [0.0] * 4,
        "assignment_temperature": 0.3,
        "fusion_temperature": args.fusion_temperature,
        "reliability_floor": 0.05 if args.protocol == "additional" else 0.0,
        "lambda_consistency": 0.025 if dataset == "Games" else 0.1,
        "lambda_usage": 0.05 if dataset == "Arts" else 0.02,
    }
    model = UMAGRTokenizer(**model_args)
    trainer = UMAGRTrainer(config, model)
    epoch, score = trainer.fit(
        paired_dataset=train.get("pair"),
        unpaired_text_dataset=train.get("text"),
        unpaired_image_dataset=train.get("image"),
        validation=valid,
    )
    raw, codes = active_catalog(model, arrays, split["catalog"], device)
    # T5 reserves 0/1 for padding/EOS and 257 slots per residual level.
    tokens = codes + 2 + np.arange(codes.shape[1])[None, :] * 257
    np.savez_compressed(root / "catalog.npz", raw=raw, codes=codes, tokens=tokens)
    return {
        "dataset": dataset,
        "mode": mode,
        "ratio": ratio,
        "seed": args.seed,
        "mask_seed": args.mask_seed,
        "protocol": args.protocol,
        "assignment_source": "manifest" if args.manifest_root is not None else "sampled",
        "fusion_temperature": model.fusion_temperature,
        "assignment_temperature": model.assignment_temperature,
        "confidence_floor": model.reliability_floor,
        "catalog": dict(
            zip(ROUTES, np.bincount(split["catalog"], minlength=3).tolist(), strict=True)
        ),
        "counts": {key: len(ids) for key, ids in split.items() if key != "catalog"},
        "tokenizer": model_args,
        "tokenizer_learning_rate": config.lr,
        "beta": config.beta,
        "tokenizer_epoch": epoch,
        "validation_loss": score,
        "tokenizer_parameters": sum(p.numel() for p in model.parameters()),
        "reassigned": int(np.any(raw != codes, axis=1).sum()),
    }
