# Unpaired Modality-Agnostic Generative Recommendation

This repository contains the implementation of
**Unpaired Modality-Agnostic Generative Recommendation**.

## Method Overview

![Overview of the UnpairGR framework](assets/method.png)

The framework combines modality-agnostic item quantization with
modality-conditioned generative recommendation.

## Setup

```bash
cd /path/to/UnpairGR
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Preparation

We follow the Amazon 2018 preprocessing convention used by MQL4GRec. Refer to
its `data_process` directory for the original download and feature-extraction
scripts.

1. Download the Amazon 2018 ratings, metadata, and product images.
2. Keep items with both usable text metadata and an image, apply 5-core
   filtering, remap user/item IDs, and sort each user's interactions
   chronologically. Use leave-one-out splitting: the last interaction is for
   testing and the second-to-last interaction is for validation.
3. Encode each item's title and description with `huggyllama/llama-7b` using
   mean pooling, and save the features as `{dataset}.emb-llama-td.npy`.
4. Encode one image per item with CLIP `ViT-L/14`, and save the features as
   `{dataset}.emb-ViT-L-14.npy`.

Prepare the three target datasets (`Arts`, `Games`, and `Instruments`) and the
six pre-training datasets (`Pet`, `Cell`, `Automotive`, `Tools`, `Toys`, and
`Sports`) with the following layout:

```text
data/
└── {dataset}/
    ├── {dataset}.inter.json
    ├── {dataset}.item.json
    ├── {dataset}.emb-llama-td.npy
    └── {dataset}.emb-ViT-L-14.npy
```

Item IDs must be zero-based and contiguous. Row `i` in both embedding arrays
must correspond to item ID `i`, and the two arrays must contain the same number
of items. `{dataset}.inter.json` must map each user ID to its full chronological
item sequence. `{dataset}.item.json` must map each internal item ID to its
metadata, including the title and description used by the text encoder.

The fully observed tokenization stage generates the paired semantic IDs for all nine datasets
and the text-only/image-only semantic IDs for the three target datasets. Do not
prepare these files manually:

```text
{dataset}.index_umagr.json
{dataset}.index_umagr_text.json
{dataset}.index_umagr_image.json
```

The [missing-modality workflow](#missing-modality) runs independently.
It requires only the interaction sequences and two feature matrices for
each selected target dataset.

## Fully observed

Set the shared paths once:

```bash
export GPU=0
export DATA_ROOT=/path/to/data
export OUT_BASE="$PWD/outputs"
```

### 1. Tokenization

Train the multimodal tokenizer and generate paired, text-only, and image-only
semantic IDs:

```bash
RUN_TOKENIZER=1 RUN_INDEX=1 \
RUN_PRETRAIN=0 RUN_FINETUNE=0 RUN_EVAL=0 \
bash run_fully_observed.sh
```

Paired consensus uses
`(reliability + 1e-6) / (text_reliability + image_reliability + 2e-6)`.

### 2. Pre-training

```bash
RUN_TOKENIZER=0 RUN_INDEX=0 \
RUN_PRETRAIN=1 RUN_FINETUNE=0 RUN_EVAL=0 \
bash run_fully_observed.sh
```

### 3. Fine-tuning

Fine-tune and evaluate Arts, Games, and Instruments:

```bash
RUN_TOKENIZER=0 RUN_INDEX=0 RUN_PRETRAIN=0 \
RUN_FINETUNE=1 RUN_EVAL=1 \
bash run_fully_observed.sh
```

To run all three stages in one command:

```bash
bash run_fully_observed.sh
```

The final command writes:

```text
outputs/fully_observed/unpairgr_fully_observed_results.csv
```

## Missing modality

This workflow implements the observation rule in Section 4.1 and Appendix A.1.
It fits a new tokenizer for each condition and trains a fresh T5 on its IDs.
The commands below use the **from-scratch comparison** with 4,854,656 T5
parameters. The fully observed workflow above includes cross-domain pretraining.

### Run one condition

For Games at 100% missingness in the Random setting, start from
`Games.inter.json`, `Games.emb-llama-td.npy` and `Games.emb-ViT-L-14.npy`
in `$DATA_ROOT/Games/`.

```bash
DATA_ROOT=/path/to/data OUT_BASE="$PWD/outputs/games_random" \
DATASETS=Games MODES=Random RATIOS=100 GPU=0 bash run_missing_modality.sh
```

Every item retains exactly one modality. The paired training and validation
groups are both empty. To run all 36 combinations of dataset, mode and
missingness ratio, use a fresh output directory.

```bash
DATA_ROOT=/path/to/data OUT_BASE="$PWD/outputs/missing_modality" \
GPU=0 bash run_missing_modality.sh
```

The ratio is the percentage of catalog items assigned a single modality
(25, 50, 75 or 100). All other items retain both views.

| Mode | Input retained for each selected item |
| --- | --- |
| TO | Text only |
| IO | Image only |
| Random | Either text or image with equal probability |

### How the observation rule is enforced

1. [Assign items](build_missing_indices.py) before reading feature rows.
   A fixed permutation reserves 5% of items for diagnostics. The assignment
   covers the entire catalog, with the rounded single-view count split
   proportionally across diagnostic and remaining items. The remaining
   items are split 9:1 for tokenizer training and validation within each
   observation group. Only visible rows are gathered and normalized by
   their root mean square.
2. [Initialize and fit the tokenizer](index/trainer_umagr.py). At each
   residual level, k-means uses visible training representations. Empty
   groups are skipped. With zero pairs, the text and image streams are
   sampled independently. Each active stream contributes reconstruction
   and quantization losses. The usage term pools assignments over visible
   views. The paired reconstruction, alignment and consistency terms vanish.
   Tokenizer selection minimizes the weighted reconstruction and quantization
   objective on visible validation inputs.
3. Freeze the selected tokenizer. Encode each item from its assigned views,
   including diagnostic items. Resolve collisions in item order by changing
   the shortest available suffix. The resulting map is fixed.
4. [Train and evaluate T5](index/recommender.py). Histories, targets,
   candidate prefixes and final item lookup use that same map. Training
   uses a history length of 20, AdamW at 0.0005, effective batch size 512
   and up to 200 epochs. Select by validation NDCG@10, then HR@10,
   then the earlier epoch. Evaluate the selected model with beam width 20.

### Settings and outputs

- `SEED=2026` controls optimization. `MASK_SEED=20260929` fixes the
  observation split across optimization seeds in this comparison.
- To supply fixed assignments, set `MANIFEST_ROOT` to a directory with files
  named `{dataset}_{mode}_r{ratio}_seed{seed}.manifest.json` in lowercase.
  The existing manifest convention uses `ot`, `oi` and `random` for TO,
  IO and Random. Include `dataset`, `missing_mode` (`text_only`, `image_only`
  or `random_missing`), `missing_ratio`, `seed`, `selected_count`, `total_items`,
  `assignment_counts` and `assignments`. Assign every item ID one of
  `full`, `text` or `image`. The assignment applies from tokenizer
  initialization through evaluation.
- For separate stages, use `RUN_TRAIN=0 RUN_EVAL=0` to build the tokenizer
  and catalog, then `RUN_BUILD=0` to train and evaluate T5. Use
  `RUN_BUILD=0 RUN_TRAIN=0` to evaluate an existing condition. Keep the
  same dataset, mode, ratio, seeds and output directory across stages.
- The default grid writes `unpairgr_missing_results.csv` to `OUT_BASE`.
  For the example above, inspect `$OUT_BASE/Games/random_r100_seed2026/`.

| File | Contents |
| --- | --- |
| `masks.npz` | Per-item routes (0 paired, 1 text, 2 image), diagnostic IDs and training/validation IDs per route |
| `observations.json` | Group counts, tokenizer selection and catalog checksums |
| `tokenizer_best.pt`, `catalog.npz` | Selected tokenizer, raw IDs, unique IDs and T5 tokens |
| `gr_config.json`, `rec_best.pt` | Recommender settings and validation-selected weights with their token map |
| `result.json`, `predictions.npz` | Validation and test metrics, ranked items and target ranks |

### CPU checks

```bash
python3 -m unittest discover -s tests -v
```

The tests check item partitions for all 36 conditions. On small synthetic
inputs they also replace withheld features with NaNs and compare the
selected tokenizer weights, validation scores and catalog IDs. A separate
test runs the full training and evaluation path with zero paired items.
