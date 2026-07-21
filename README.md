# AlignGPR

## Progressive Category-Collaborative Alignment for Generative POI Recommendation

This repository contains the anonymized implementation of **AlignGPR** for the KDD double-blind review process. It provides an end-to-end pipeline for:

1. encoding POI categories and user time-category preference profiles;
2. fusing semantic representations with collaborative representations from STHGCN;
3. learning separate POI and user Semantic IDs with RQ-VAE;
4. converting and collision-resolving the generated SIDs;
5. progressively aligning SIDs, categories, preferences, users, and trajectories through three SFT stages; and
6. evaluating next-POI generation with constrained beam search.

All released paths use `/path/to/your/...` placeholders. Replace them before running the code.

---

## Overview

```text
POI category text ---------------- Qwen3-Embedding-0.6B ----- 1024-d
                                                             |
STHGCN POI representation ---------------------------------- 128-d
                                                             |
                                                             v
                                                  1152-d POI embedding
                                                             |
                                                          RQ-VAE
                                                             |
                                              lowercase POI SID tokens

User time-category profile -------- Qwen3-Embedding-4B ------- 2560-d
                                                             |
STHGCN user representation --------------------------------- 128-d
                                                             |
                                                             v
                                                  2688-d user embedding
                                                             |
                                                          RQ-VAE
                                                             |
                                              uppercase user SID tokens

POI/User SIDs -> collision resolution -> Stage 1 -> Stage 2 -> Stage 3
                                                   |
                                                   v
                                      constrained next-POI generation
```

### POI representation

```text
POI embedding = category semantic embedding || collaborative embedding
              = 1024 + 128
              = 1152 dimensions
```

A POI SID uses lowercase level prefixes:

```text
<a_12><b_37><c_5>
```

### User representation

```text
User embedding = time-category preference embedding || collaborative embedding
               = 2560 + 128
               = 2688 dimensions
```

A user SID uses uppercase level prefixes:

```text
<A_21><B_6><C_104>
```

### Progressive training

| Stage | Main goal | Default tasks |
|---|---|---|
| Stage 1 | Establish category, preference, POI-SID, and user-SID alignment while training newly added SID-token embeddings. | 4, 5, 6, 7 |
| Stage 2 | Jointly optimize language-level knowledge alignment and trajectory-level preference alignment. | 4, 5, 6, 7, 8, 9 |
| Stage 3 | Fine-tune the aligned model for next-POI SID generation. | 1 |

---

## Repository Structure

| File or directory | Description |
|---|---|
| `README.md` | End-to-end reproduction instructions. |
| `requirements.txt` | Python dependencies used by representation construction, RQ-VAE, SFT, and evaluation. |
| `Category Embedding/category_text2emb.py` | Encodes POI category text and serialized user time-category profiles with a Qwen embedding model. |
| `Category Embedding/category.sh` | Example launcher for POI category embeddings using `Qwen3-Embedding-0.6B`. |
| `Category Embedding/user_4B.sh` | Example launcher for user time-category profile embeddings using `Qwen3-Embedding-4B`. |
| `Category Embedding/utils.py` | Shared text processing and file utilities. |
| `RQVAE/embedding_process/conca.py` | Concatenates the 1024-d POI semantic embedding and 128-d POI collaborative embedding. |
| `RQVAE/embedding_process/conca_user.py` | Concatenates the 2560-d user semantic embedding and 128-d user collaborative embedding. |
| `RQVAE/main.py` | RQ-VAE training entry point. |
| `RQVAE/trainer.py` | RQ-VAE optimization, validation, collision-rate tracking, and checkpoint management. |
| `RQVAE/models/` | Encoder, decoder, residual quantizer, VQ/EMA-VQ, K-means, and Sinkhorn modules. |
| `RQVAE/run.sh` | Trains the POI RQ-VAE. |
| `RQVAE/run_user.sh` | Trains the user RQ-VAE. |
| `RQVAE/run_poi_cf.sh` | Quantizes POI embeddings with the trained POI RQ-VAE. |
| `RQVAE/run_poi_cf_user.sh` | Quantizes user embeddings with the trained user RQ-VAE. |
| `RQVAE/generate_poi_cf.py` | Generates lowercase POI SID strings. |
| `RQVAE/generate_poi_cf_user.py` | Generates uppercase user SID strings. |
| `RQVAE/convert_csv_poi.py` | Converts `item2tokens` in `tokens.json` to `poi_id,sid` CSV format. |
| `RQVAE/convert_csv_user.py` | Converts `user2tokens` in `tokens.json` to `user_id,sid` CSV format. |
| `RQVAE/conver_csv_poi.py` | Backward-compatible alias for the earlier misspelled POI converter filename. |
| `RQVAE/resolve_sid_collisions.py` | Resolves POI or user SID collisions by changing the final code according to embedding similarity while enforcing global SID uniqueness. |
| `data.py` | Dataset definitions and prompt construction for all progressive SFT objectives and evaluation. |
| `sft.py` | Main supervised fine-tuning entry point. |
| `sft_stage1.sh` | Stage 1 progressive-alignment launcher. |
| `sft_stage2.sh` | Stage 2 progressive-alignment launcher. |
| `sft_stage3.sh` | Stage 3 next-POI fine-tuning launcher. |
| `LogitProcessor.py` | Prefix constraint for valid POI SID decoding. |
| `evaluate.py` | Constrained next-POI generation. |
| `evaluate.sh` | Multi-GPU split, inference, merge, and metric pipeline. |
| `split.py` | Splits evaluation data into GPU shards. |
| `merge.py` | Merges shard-level prediction files. |
| `calc.py` | Computes HR, NDCG, and MRR. |
| `info_file.py` | Converts POI SID CSV files into the auxiliary SID information format. |

---

## Installation

The released environment uses Python 3.11.

```bash
conda create -n aligngpr python=3.11 -y
conda activate aligngpr
pip install -r requirements.txt
```

The dependency file includes CUDA-specific PyTorch, TorchRec, and FBGEMM packages from the released environment. Adjust the CUDA wheels when using a different driver or CUDA toolkit.

The SFT launchers use distributed `torchrun`. Update `CUDA_VISIBLE_DEVICES`, `--nproc_per_node`, batch sizes, and master ports for the available hardware.

---

## Required Inputs

### Text inputs

`Category Embedding/category_text2emb.py` reads `POI_category.csv` from the directory passed to `--root`.

```csv
poi_id,category
0,Restaurant
1,Coffee Shop
2,Art Museum
```

The same encoder is used for user time-category preference profiles after each profile is serialized into the expected identifier-text schema.

### Collaborative inputs

The collaborative encoder should export 128-dimensional entity representations:

```text
poi_emb.npy
user_emb.npy
```

STHGCN training and hyperparameter settings can be reproduced with the open-source implementation of the corresponding work. This repository starts from its exported POI and user embeddings.

### SFT inputs

The progressive SFT pipeline uses the following processed files:

```text
train.csv
valid.csv
test.csv
POI_category.csv
poi_sid.csv
user_sid.csv
user_preference.json
user_preference_train.json
poi_user_counts.csv
```

Entity order and identifiers must remain consistent across interaction data, embeddings, category files, and SID files.

---

## End-to-End Usage

### Step 1: Generate semantic category representations

```bash
cd "Category Embedding"
bash category.sh
bash user_4B.sh
```

Equivalent commands:

```bash
python category_text2emb.py \
    --dataset YOUR_POI_NAME \
    --root /path/to/your/poi_text_directory \
    --output_dir /path/to/your/poi_embedding_directory \
    --plm_checkpoint /path/to/your/models/Qwen3-Embedding-0.6B \
    --gpu_id 0
```

```bash
python category_text2emb.py \
    --dataset YOUR_USER_PROFILE_NAME \
    --root /path/to/your/user_profile_directory \
    --output_dir /path/to/your/user_embedding_directory \
    --plm_checkpoint /path/to/your/models/Qwen3-Embedding-4B \
    --gpu_id 0
```

The generated filename follows:

```text
<dataset>.emb-<plm_name>-td.npy
```

### Step 2: Fuse semantic and collaborative embeddings

```bash
cd ../RQVAE/embedding_process
python conca.py
python conca_user.py
```

The concatenation order is always:

```text
fused embedding = semantic embedding || collaborative embedding
```

| Entity | Semantic dimension | Collaborative dimension | Fused dimension |
|---|---:|---:|---:|
| POI | 1024 | 128 | 1152 |
| User | 2560 | 128 | 2688 |

Verify row-level alignment before training. The helper scripts truncate mismatched matrices to the smaller row count, but truncation cannot repair inconsistent entity ordering.

### Step 3: Train and quantize POIs

Edit the anonymized paths in `RQVAE/run.sh` and `RQVAE/run_poi_cf.sh`.

```bash
cd ..
bash run.sh
bash run_poi_cf.sh
```

The example POI tokenizer uses:

```text
input dimension: 1152
latent dimension: 64
RQ levels: 3
codebook sizes: [64, 64, 64]
VQ type: EMA
learning rate: 1e-3
```

### Step 4: Train and quantize users

Edit the paths in `RQVAE/run_user.sh` and `RQVAE/run_poi_cf_user.sh`.

```bash
bash run_user.sh
bash run_poi_cf_user.sh
```

The example user tokenizer uses:

```text
input dimension: 2688
latent dimension: 64
RQ levels: 3
codebook sizes: [128, 128, 128]
VQ type: EMA
learning rate: 1e-3
```

When PCA is disabled, ensure that `RQVAE/main.py` does not overwrite the user-side `--in_dim 2688` argument with the POI-side value `1152`.

### Step 5: Convert generated SID JSON files to CSV

Convert POI SIDs:

```bash
python convert_csv_poi.py \
    --input_file /path/to/your/poi_tokens/tokens.json \
    --output_file /path/to/your/poi_sid_raw.csv
```

Convert user SIDs:

```bash
python convert_csv_user.py \
    --input_file /path/to/your/user_tokens/tokens.json \
    --output_file /path/to/your/user_sid_raw.csv
```

The outputs are:

```csv
poi_id,sid
0,<a_12><b_37><c_5>
```

```csv
user_id,sid
0,<A_21><B_6><C_104>
```

### Step 6: Resolve SID collisions

Collision resolution is applied to **both POI and user SIDs** before SFT. For each duplicated three-level SID, the smallest entity ID is retained. Each remaining duplicate receives a new final-level code selected from the nearest entities in the supplied embedding space. Every generated SID is checked against a global used-SID set.

#### POI example

```bash
python resolve_sid_collisions.py \
    --entity_type poi \
    --input_csv /path/to/your/poi_sid_raw.csv \
    --output_csv /path/to/your/poi_sid.csv \
    --embedding_path /path/to/your/poi_emb.npy \
    --codebook_size 64
```

For datasets such as TKY where entity ID `0` is a reserved invalid vector:

```bash
python resolve_sid_collisions.py \
    --entity_type poi \
    --input_csv /path/to/your/poi_sid_raw.csv \
    --output_csv /path/to/your/poi_sid.csv \
    --embedding_path /path/to/your/poi_emb.npy \
    --codebook_size 64 \
    --drop_id_zero
```

#### User example

```bash
python resolve_sid_collisions.py \
    --entity_type user \
    --input_csv /path/to/your/user_sid_raw.csv \
    --output_csv /path/to/your/user_sid.csv \
    --embedding_path /path/to/your/user_emb.npy \
    --codebook_size 128
```

Embedding-row alignment is controlled by:

```text
embedding row = entity ID + embedding_index_offset
```

Examples:

```text
--embedding_index_offset 0
```

Use this when entity IDs directly index the embedding matrix.

```text
--embedding_index_offset 1
```

Use this when CSV ID `0` corresponds to embedding row `1` because row `0` is a reserved padding vector.

```text
--embedding_index_offset -1
```

Use this when one-based entity IDs map to a zero-based embedding matrix without a padding row.

Always use an embedding matrix whose entity order matches the SID CSV.

### Step 7: Progressive three-stage SFT

Return to the repository root:

```bash
cd ..
```

#### Stage 1

```bash
bash sft_stage1.sh
```

Default setup:

```text
tasks: 4, 5, 6, 7
freeze language model: true
train newly added SID embeddings: true
epochs: 20
learning rate: 5e-4
```

#### Stage 2

Set `--base_model` to the selected Stage 1 checkpoint:

```bash
bash sft_stage2.sh
```

Default setup:

```text
tasks: 4, 5, 6, 7, 8, 9
freeze language model: false
epochs: 10
learning rate: 1e-4
```

#### Stage 3

Set `--base_model` to the selected Stage 2 checkpoint:

```bash
bash sft_stage3.sh
```

Default setup:

```text
task: 1
leave-one-out augmentation: up to 20 targets per trajectory
freeze language model: false
epochs: 10
learning rate: 4e-5
```

Run the stages sequentially:

```text
Stage 1 checkpoint -> Stage 2 checkpoint -> Stage 3 checkpoint
```

---

## SFT Task Definitions

| Task ID | Dataset class | Objective |
|---:|---|---|
| 1 | `POISeqSFTDataset` | Predict the next POI SID from the chronological POI history. |
| 2 | `POICategoryPredSFTDataset` | Predict category information from trajectory context. |
| 3 | `POICategoryHistorySFTDataset` | Model category-aware POI histories. |
| 4 | `POISid2CategorySFTDataset` | Map a POI SID to its category text. |
| 5 | `UserPreferenceSFTDataset` | Map a user SID to the user's time-category preference profile. |
| 6 | `Preference2UserSFTDataset` | Map a preference profile back to its user SID. |
| 7 | `POIUserCategory2SidSFTDataset` | Align POI, user, and category relations with the SID spaces. |
| 8 | `POISeq2PreferenceSFTDataset` | Infer a user preference profile from a POI trajectory. |
| 9 | `CPTUserTrajectoryDataset` | Align user SIDs with trajectory-level behavior. |

---

## Evaluation

Edit the paths and GPU IDs in `evaluate.sh`:

```bash
bash evaluate.sh
```

The evaluation pipeline:

1. splits the test CSV into GPU shards;
2. performs constrained beam-search generation;
3. merges shard-level predictions; and
4. computes ranking metrics.

The released metric implementation reports:

```text
HR@1, HR@3, HR@5, HR@10, HR@20
NDCG@1, NDCG@3, NDCG@5, NDCG@10, NDCG@20
MRR
```

`LogitProcessor.py` restricts each decoding prefix to valid POI SID continuations.

---

## Reproduction Checklist

- Replace every `/path/to/your/...` placeholder.
- Preserve entity ordering across text files, embeddings, SID mappings, and trajectories.
- Use `1152` as the POI RQ-VAE input dimension.
- Use `2688` as the user RQ-VAE input dimension.
- Apply SID collision resolution to both POIs and users.
- Use `--drop_id_zero` only when entity ID `0` is a reserved invalid entity.
- Set `--embedding_index_offset` according to the exact embedding-ID alignment.
- Verify that `poi_sid.csv` and `user_sid.csv` contain globally unique SIDs.
- Load the Stage 1 checkpoint in Stage 2 and the Stage 2 checkpoint in Stage 3.
- Adjust `torchrun` GPU counts, ports, and batch sizes for the local machine.
- Exclude checkpoints, raw data, API keys, private paths, and experiment logs from the anonymous repository.

---

## Collaborative Encoder

STHGCN is used as the collaborative encoder. Its training procedure and hyperparameter configuration can be reproduced directly from the corresponding open-source implementation. Export its 128-dimensional POI and user representations, then start from the embedding-fusion step in this repository.

---

## Citation

Citation information will be released after the anonymous review period.

---

## Contact

Author and institution information is intentionally omitted during double-blind review.
