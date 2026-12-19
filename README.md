# Unpaired Modality-Agnostic Generative Recommendation

This repository contains the implementation of
**Unpaired Modality-Agnostic Generative Recommendation**.

## Method Overview

![Overview of the UnpairGR framework](assets/method.png)

UnpairGR maps paired, text-only and image-only items into one semantic ID
space. Two projections feed a shared three-layer Transformer (four heads,
hidden size 256). Each item receives four codes from the same four residual
codebooks, with 256 entries per level. T5 predicts the next item from the
sequence of these IDs.

| Experiment | Entry point | Recommender initialization |
| --- | --- | --- |
| Fully observed inputs with cross-domain pretraining | `bash run_fully_observed.sh` | Pretrain on six source datasets, then fine-tune per target dataset |
| Matched observations in Section 4.1 and Appendix A.1 | `bash run_missing_modality.sh` | A fresh T5 for each condition |
| Additional comparisons with matched T5 initialization | `PROTOCOL=additional bash run_missing_modality.sh` | A fresh T5 with the same initialization for a given seed |

The commands implement the three-layer UnpairGR model in Section 3. The 50% paired
ablation study in Appendix A.4 uses its own expanded pretrained vocabulary.
The ratios in Figure 3 apply only to target items with fixed histories and
models. The missing-modality command varies training and evaluation inputs
for the whole catalog. The ratio counts items that retain exactly one view.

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
   chronologically. Reserve each user’s last interaction for testing and the
   preceding interaction for validation.
3. Encode the available title, brand and description with `huggyllama/llama-7b` using
   mean pooling, and save the 4,096-dimensional features as `{dataset}.emb-llama-td.npy`.
4. Encode one image per item with CLIP `ViT-L/14` and save the 768-dimensional features as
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

For each view, confidence is one minus the average assignment entropy
normalized by `log(256)`. Section 3.1.2 gives the text weight as
`(c_text + 1e-6) / (c_text + c_image + 2e-6)`. The image receives the
remaining weight. Single-view items bypass fusion.

Both entry points select the nearest code at every level. A stop-gradient
update preserves the encoder gradient through later residuals. After fitting,
both use [the same suffix rule](index/semantic_ids.py) in ascending item ID
order. A collision changes the shortest suffix that has an unused value.
This preserves the longest available prefix.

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
The T5 model has four encoder and four decoder layers, hidden size 128,
six attention heads, feed-forward size 1,024 and 3,086 vocabulary entries
(4,854,656 parameters). Both missing-modality settings start from the frozen
features and interaction sequences. Neither reads a fully observed semantic
ID file or a previously trained target recommender.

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

### Paper settings and additional comparisons

The single-view loss weight β scales the reconstruction and quantization
losses for text-only and image-only products. The default follows Figure 7
in Appendix C. Only the additional comparison on Instruments uses β = 0.25.

| Protocol | Arts | Games | Instruments |
| --- | ---: | ---: | ---: |
| `PROTOCOL=paper` (default) | 0.5 | 0.5 | 0.5 |
| `PROTOCOL=additional` | 0.5 | 0.5 | 0.25 |

With fully observed inputs, both single-view groups are empty and β has no
effect. The tokenizer saves `beta` in `observations.json`. The evaluation
summary includes it for each run. When reusing a catalog with missing views,
the saved β must match the selected protocol. To change β, rebuild the
tokenizer with `RUN_BUILD=1` in a fresh `OUT_BASE`.

`PROTOCOL=paper` is the default. It samples `round(r * N)` distinct items
uniformly without replacement, where `r` is the missingness ratio as a
fraction. The default mask seed is 2026. The model uses the confidence
formula above and trains on the four target codes in Section 3.3. A
candidate score is the sum of the four conditional log probabilities.

`PROTOCOL=additional` selects the matched, from-scratch comparison. It fixes
the observation split across optimization seeds (`MASK_SEED=20260929`)
and stratifies the selected count by diagnostic membership. It floors each
confidence score at 0.05 before smoothing. The T5 training sequences include
an end-of-sequence marker. The item ID still has four positions, and only those four codes
contribute to the ranking score. `FUSION_TEMPERATURE` controls the fusion weights alone. The
assignment consistency and usage losses keep temperature 0.30.

For the additional zero-pair comparison, run the following commands.

```bash
export DATA_ROOT=/path/to/data
export OUT_BASE="$PWD/outputs/zero_pair"
PROTOCOL=additional DATASETS=Games MODES=Random RATIOS=100 bash run_missing_modality.sh
```

With 13,839 Games items, the default additional split reserves 692 for
diagnostics. Training contains 5,912 text-only and 5,920 image-only items.
Validation contains 657 text-only and 658 image-only items. The paired
count is zero in training, validation and the recommendation catalog.

To test whether withheld views affect the frozen IDs, run the diagnostic
after training. It replaces only withheld rows with Gaussian noise normalized
to unit root mean square. It compares raw and final recommendation IDs,
then separately compares two-view references. It reads the selected weights
and leaves the training data, checkpoints and recommendation catalog unchanged.

```bash
python3 check_visibility.py --data-root "$DATA_ROOT" \
  --run-dir "$OUT_BASE/additional/Games/random_r100_seed2026"
```

Set `RATIOS=0` to train a fully observed reference with the same
from-scratch recommender. This setting keeps both views of every item.

### How the observation rule is enforced

1. [Assign items](build_missing_indices.py) before reading feature rows.
   A fixed permutation reserves 5% of items for diagnostics. The assignment
   covers the entire catalog, including the diagnostic subset. The remaining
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

- `SEED=2026` controls optimization. `MASK_SEED` controls the observation
  split independently. Both temperatures default to 0.30.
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
  same protocol, dataset, mode, ratio, seeds, temperature, manifest setting
  and output directory across stages. Use a separate `OUT_BASE` for each
  temperature or alternative assignment at the same ratio.
- The default grid writes `unpairgr_missing_results.csv` to `OUT_BASE`.
  The summary includes all completed conditions in that directory.
  Each run writes to `OUT_BASE/{protocol}/{dataset}/{mode}_r{ratio}_seed{seed}/`
  with a lowercase mode name.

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
