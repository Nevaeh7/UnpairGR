import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

if __package__:
    from .device_utils import get_preferred_device, is_cuda_device
    from .models.uma_gr import UMAGRTokenizer, code_prefixes
    from .semantic_ids import unique_ids
else:
    from device_utils import get_preferred_device, is_cuda_device
    from models.uma_gr import UMAGRTokenizer, code_prefixes
    from semantic_ids import unique_ids


class EmbeddingDataset(Dataset):
    def __init__(
        self,
        data_root,
        dataset,
        text_embedding_file,
        image_embedding_file,
        input_mode,
    ):
        self.mode = input_mode
        self.text_embeddings = None
        self.image_embeddings = None

        text_path = os.path.join(data_root, dataset, f"{dataset}{text_embedding_file}")
        image_path = os.path.join(data_root, dataset, f"{dataset}{image_embedding_file}")
        has_text = os.path.exists(text_path)
        has_image = os.path.exists(image_path)

        if input_mode == "auto":
            if has_text and has_image:
                self.mode = "paired"
            elif has_text:
                self.mode = "text"
            elif has_image:
                self.mode = "image"
            else:
                raise FileNotFoundError(
                    f"[{dataset}] missing both text/image embeddings under {data_root}"
                )

        if self.mode in {"paired", "text"}:
            if not has_text:
                raise FileNotFoundError(f"[{dataset}] missing text embeddings: {text_path}")
            self.text_embeddings = np.load(text_path)

        if self.mode in {"paired", "image"}:
            if not has_image:
                raise FileNotFoundError(f"[{dataset}] missing image embeddings: {image_path}")
            self.image_embeddings = np.load(image_path)

        if self.mode == "paired" and len(self.text_embeddings) != len(self.image_embeddings):
            raise ValueError(
                f"[{dataset}] text/image length mismatch: "
                f"{len(self.text_embeddings)} vs {len(self.image_embeddings)}"
            )

    def __len__(self):
        if self.text_embeddings is not None:
            return len(self.text_embeddings)
        return len(self.image_embeddings)

    def __getitem__(self, index):
        batch = {}
        if self.text_embeddings is not None:
            batch["text"] = torch.FloatTensor(self.text_embeddings[index])
        if self.image_embeddings is not None:
            batch["image"] = torch.FloatTensor(self.image_embeddings[index])
        return batch


def parse_args():
    parser = argparse.ArgumentParser(description="Generate UnpairGR semantic IDs")
    parser.add_argument("--datasets", type=str, required=True)
    parser.add_argument("--ckpt_path", type=str, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--text_embedding_file", type=str, default=".emb-llama-td.npy")
    parser.add_argument("--image_embedding_file", type=str, default=".emb-ViT-L-14.npy")
    parser.add_argument("--output_file", type=str, default=".index_umagr.json")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--batch_size", type=int, default=1024)
    parser.add_argument("--fuse_mode", type=str, default="consensus", choices=["mean", "text", "image", "consensus"])
    parser.add_argument(
        "--input_mode",
        type=str,
        default="paired",
        choices=["paired", "text", "image", "auto"],
        help="Embeddings used when generating semantic IDs.",
    )
    return parser.parse_args()


def resolve_output_path(data_root, dataset, output_file):
    output_path = Path(output_file)
    if output_path.is_absolute() or output_path.parent != Path("."):
        return output_path
    return Path(data_root) / dataset / f"{dataset}{output_file}"


def build_model(ckpt_args):
    return UMAGRTokenizer(
        text_in_dim=ckpt_args.text_in_dim,
        image_in_dim=ckpt_args.image_in_dim,
        shared_dim=ckpt_args.shared_dim,
        trunk_layers=ckpt_args.trunk_layers,
        trunk_heads=ckpt_args.trunk_heads,
        trunk_dropout=ckpt_args.trunk_dropout,
        num_emb_list=ckpt_args.num_emb_list,
        quant_e_dim=ckpt_args.quant_e_dim,
        kmeans_init=ckpt_args.kmeans_init,
        kmeans_iters=ckpt_args.kmeans_iters,
        sk_epsilons=ckpt_args.sk_epsilons,
        sk_iters=ckpt_args.sk_iters,
        use_linear=ckpt_args.use_linear,
        share_trunk=not getattr(ckpt_args, "no_shared_trunk", False),
        share_codebook=not getattr(ckpt_args, "no_shared_codebook", False),
        assignment_temperature=getattr(ckpt_args, "assignment_temperature", 0.3),
        lambda_consistency=getattr(ckpt_args, "lambda_consistency", 0.0),
        lambda_usage=getattr(ckpt_args, "lambda_usage", 0.0),
        reliability_floor=getattr(ckpt_args, "reliability_floor", 0.0),
        fusion_temperature=getattr(ckpt_args, "fusion_temperature", None),
        reliability_epsilon=getattr(ckpt_args, "reliability_epsilon", 1e-6),
    )


def main():
    config = parse_args()
    device = get_preferred_device(config.device)
    config.device = str(device)
    ckpt = torch.load(config.ckpt_path, map_location=torch.device("cpu"), weights_only=False)
    ckpt_args = ckpt["args"]
    model = build_model(ckpt_args)
    model.load_state_dict(ckpt["state_dict"])
    model = model.to(device)
    model.eval()

    prefixes = code_prefixes(len(ckpt_args.num_emb_list))

    for dataset in [d.strip() for d in config.datasets.split(",") if d.strip()]:
        data = EmbeddingDataset(
            config.data_root,
            dataset,
            config.text_embedding_file,
            config.image_embedding_file,
            config.input_mode,
        )
        loader = DataLoader(
            data,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=is_cuda_device(device),
        )

        all_indices = []
        for batch in tqdm(loader, desc=f"Generate {dataset} [{data.mode}]"):
            text_batch = batch.get("text")
            image_batch = batch.get("image")
            if text_batch is not None:
                text_batch = text_batch.to(config.device)
            if image_batch is not None:
                image_batch = image_batch.to(config.device)
            indices, _ = model.get_indices(
                text_x=text_batch,
                image_x=image_batch,
                use_sk=False,
                fuse_mode=config.fuse_mode,
            )
            all_indices.extend(indices.cpu().numpy().tolist())
        # Enumerate the fixed row order, independent of distances or batch size.
        all_indices = unique_ids(all_indices, ckpt_args.num_emb_list[0])

        all_indices_dict = {}
        for item, indices in enumerate(all_indices):
            all_indices_dict[item] = [
                prefixes[level].format(int(code))
                for level, code in enumerate(indices)
            ]

        output_path = resolve_output_path(config.data_root, dataset, config.output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as fp:
            json.dump(all_indices_dict, fp, indent=4)
        print(f"Saved {dataset} semantic IDs to {output_path} (input_mode={data.mode})")


if __name__ == "__main__":
    main()
