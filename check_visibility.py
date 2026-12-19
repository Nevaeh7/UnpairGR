"""Compare active IDs and two-view reference IDs after fitting a tokenizer."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from build_missing_indices import active_catalog, feature_arrays
from index.models.uma_gr import UMAGRTokenizer


@torch.no_grad()
def compare(model, arrays, routes, device):
    """Perturb only withheld rows. The paired reference is diagnostic only."""
    changed = {}
    generator = torch.Generator().manual_seed(9122)
    for name, hidden_route in (("text", 2), ("image", 1)):
        source = arrays[name]
        hidden = routes == hidden_route
        values = np.array(source, dtype=np.float32, copy=True)
        # VisibleRows performs the same per-row RMS normalization on both inputs.
        values[hidden] = torch.randn(
            (int(hidden.sum()), source.shape[1]), generator=generator
        ).numpy()
        changed[name] = values
    raw, final = active_catalog(model, arrays, routes, device)
    new_raw, new_final = active_catalog(model, changed, routes, device)
    paired = np.zeros_like(routes)
    reference, _ = active_catalog(model, arrays, paired, device)
    perturbed, _ = active_catalog(model, changed, paired, device)
    return {
        "items": len(routes),
        "withheld_vectors_replaced": int(np.count_nonzero(routes)),
        "raw_ids_changed": int(np.any(raw != new_raw, axis=1).sum()),
        "final_ids_changed": int(np.any(final != new_final, axis=1).sum()),
        "two_view_reference_ids_changed": int(np.any(reference != perturbed, axis=1).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    root = args.run_dir
    metadata = json.loads((root / "observations.json").read_text())
    arrays = feature_arrays(args.data_root, metadata["dataset"])
    with np.load(root / "masks.npz", allow_pickle=False) as saved:
        routes = saved["catalog"]
    if len(routes) != len(arrays["text"]):
        raise ValueError("The catalog and input features must cover the same items")
    state = torch.load(root / "tokenizer_best.pt", map_location="cpu", weights_only=True)
    model = UMAGRTokenizer(**metadata["tokenizer"])
    model.load_state_dict(state["model"])
    model.to(args.device).requires_grad_(False).eval()
    result = compare(model, arrays, routes, args.device)
    print(json.dumps(result, indent=2))
    if result["raw_ids_changed"] or result["final_ids_changed"]:
        raise RuntimeError("Active IDs depend on a withheld view")


if __name__ == "__main__":
    main()
