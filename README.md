<p align="center">
  <img src="assets/readme-header-a.svg" alt="UESTC · AlignGPR · KDD 2027 Research Track" width="100%">
</p>

<h3 align="center">From Category to Venue: Progressive Category-Collaborative<br>Semantics Aligned Generative POI Recommendation</h3>

<p align="center">
  Yuxi Huang · Silin Zhou · Wenwen Zhao · Shen Gao · Shuo Shang
</p>

<p align="center">
  <a href="https://kdd2027.kdd.org/"><img src="https://img.shields.io/badge/KDD_2027-Research_Track-7865A9?style=flat-square" alt="KDD 2027 · Research Track"></a>
  <a href="https://arxiv.org/abs/2611.41578"><img src="https://img.shields.io/badge/arXiv-2611.41578-B31B1B?style=flat-square" alt="arXiv:2611.41578"></a>
  <a href="#installation"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.11"></a>
  <a href="#license"><img src="https://img.shields.io/badge/Code_License-MIT-5E8D78?style=flat-square" alt="Code License: MIT"></a>
</p>

<p align="center">
  <a href="#overview">📖&nbsp;Overview</a> ·
  <a href="#framework">🧩&nbsp;Framework</a> ·
  <a href="#installation">⚙️&nbsp;Installation</a> ·
  <a href="#prepared-data">📥&nbsp;Data</a> ·
  <a href="#end-to-end-usage">🚀&nbsp;Training</a> ·
  <a href="#evaluation">📊&nbsp;Evaluation</a><br>
  <a href="#acknowledgements">🙏&nbsp;Acknowledgements</a> ·
  <a href="#license">📄&nbsp;License</a> ·
  <a href="#contact">✉️&nbsp;Contact</a> ·
  <a href="#citation">📝&nbsp;Citation</a>
</p>

This repository provides the implementation of **AlignGPR**, a framework for generative next-POI recommendation that aligns POI categories and collaborative signals with user mobility intent through semantic identifiers and progressive LLM alignment.

<a id="overview"></a>

## 📖 Overview

**POI category → Mobility intent → Behavioral pattern.** We view category semantics and collaborative signals as tightly connected aspects of intent-driven mobility, rather than independent features: POI categories reveal users' visit purposes, while user-POI interactions further ground these category-level purposes in implicit and personalized behavioral preferences. AlignGPR connects these complementary signals to generate personalized next-POI recommendations. ***POI recommendation is inherently category-collaborative.***

<p align="center">
  <a href="assets/intro.pdf"><img src="assets/intro.png" alt="Motivation for AlignGPR: aligning mobility intent, textual semantics, and collaborative semantics." width="100%"></a>
</p>

<p align="center"><em>Motivation and insight. Click the figure to view the original PDF.</em></p>

<a id="framework"></a>

## 🧩 Framework

<p align="center">
  <a href="assets/framework.pdf"><img src="assets/framework.png" alt="AlignGPR framework: dual category-collaborative tokenization followed by concept-level, knowledge-level, and task-level LLM alignment." width="100%"></a>
</p>

<p align="center"><em>The overall framework of AlignGPR. Click the figure to view the original PDF.</em></p>

- **Dual Category-Collaborative Tokenization** integrates category knowledge with collaborative signals to construct POI and user semantic identifiers (SIDs) through residual quantization.
- **Progressive Multi-level LLM Alignment** connects SIDs with language, trajectory preferences, and next-POI prediction through concept-level, knowledge-level, and task-level alignment.

### Implementation pipeline

1. encoding POI categories and user time-category preference profiles;
2. fusing semantic representations with collaborative representations from STHGCN;
3. learning separate POI and user Semantic IDs with RQ-VAE;
4. converting and collision-resolving the generated SIDs;
5. progressively aligning SIDs, categories, preferences, users, and trajectories through three SFT stages; and
6. evaluating next-POI generation with constrained beam search.

The representation and training launchers use `/path/to/your/...` placeholders. Replace them before running the code.

### POI representation

We use `Qwen3-Embedding-0.6B` to encode POI category semantics.

```text
POI embedding = category semantic embedding || collaborative embedding
              = 1024 + 128
              = 1152 dimensions
```

A POI SID is represented as:

```text
<a_12><b_37><c_5>
```

### User representation

We use `Qwen3-Embedding-4B` to encode user time-category preference profiles.

> [!NOTE]
> User preference profiles are constructed using only the training set. For each trajectory, we recommend using all available historical check-ins or the most recent 300 check-ins from the training set.

```text
User embedding = time-category preference embedding || collaborative embedding
               = 2560 + 128
               = 2688 dimensions
```

A user SID is represented as:

```text
<A_21><B_6><C_104>
```

### Progressive training

| Stage | Main goal | Default tasks |
|---|---|---|
| Stage 1 | Establish category, preference, POI-SID, and user-SID alignment while training newly added SID-token embeddings. | 4, 5, 6, 7 |
| Stage 2 | Jointly optimize language-level knowledge alignment and trajectory-level preference alignment. | 4, 5, 6, 7, 8, 9 |
| Stage 3 | Fine-tune the aligned model for next-POI SID generation. | 1 |

Tasks 2 and 3 are not used and are outside the scope of this paper and the released implementation.

---

<a id="repository-structure"></a>

## 📁 Repository Structure

| File or directory | Description |
|---|---|
| `README.md` | End-to-end reproduction instructions. |
| `data_preparation/` | Prepared-data downloads, category and date mapping, trajectory construction, and worked examples. |
| `data_preparation/resources/` | The Foursquare hierarchy snapshot and explicit dataset mapping rules. |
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
| `RQVAE/generate_poi_cf.py` | Generates POI SID strings. |
| `RQVAE/generate_poi_cf_user.py` | Generates user SID strings. |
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

<a id="installation"></a>

## ⚙️ Installation

The released environment uses Python 3.11.

```bash
conda create -n aligngpr python=3.11 -y
conda activate aligngpr
pip install -r requirements.txt
```

The dependency file includes CUDA-specific PyTorch, TorchRec, and FBGEMM packages from the released environment. Adjust the CUDA wheels when using a different driver or CUDA toolkit.

The SFT launchers use distributed `torchrun`. Update `CUDA_VISIBLE_DEVICES`, `--nproc_per_node`, batch sizes, and master ports for the available hardware.

---

<a id="prepared-data"></a>

## 📥 Prepared Data

We provide prepared trajectory and category files for **NYC**, **TKY**, and **CA**, together with the source samples and preprocessing code. Choose the prepared inputs for reproduction, or rebuild them from `sample.csv` using the steps below.

| Dataset | Training | Validation | Test, each setting | Categories |
|---|---:|---:|---:|---|
| NYC | 11,022 | 1,486 | 1,447 | Foursquare hierarchy |
| TKY | 51,661 | 7,174 | 7,079 | Foursquare hierarchy |
| CA | 36,374 | 3,744 | 2,864 | Flat categories |

Each prepared archive includes `train.csv`, `valid.csv`, `test_50.csv`, `test_300.csv`, `POI_category.csv`, `day_of_week_mapping.csv`, and `poi_user_counts.csv`. Source samples and upstream input files are packaged separately.

**[📦 Download packages and view file details](data_preparation/DATASETS.md)** · **[🔎 Inspect a generated NYC example](data_preparation/examples/NYC.md)**

The archives are available in the [data-v1 release](https://github.com/yxhuang-Jade/AlignGPR/releases/tag/data-v1).

<a id="data-preparation"></a>

## 🛠️ Data Preparation

> [!NOTE]
> **🧩 Sequence construction.** Our preprocessing follows [GNPR-SID](https://github.com/wds1996/GNPR-SID) and [Think2Go](https://github.com/zhuang999/Think2Go_KDD26), using a limit of 50 check-ins for training and 50 or 300 for evaluation. We have reproduced this pipeline and verified that its outputs match the data used in our experiments.

> [!TIP]
> **🔁 Alternative preprocessing.** You can also use the [ROS preprocessing pipeline](https://github.com/amap-cvlab/Reasoning-Over-Space#-1-dataset-preprocessing), which yields comparable recommendation performance in our experiments.

Extract the source archives into `data/`, then regenerate the inputs on CPU:

```bash
pip install -r data_preparation/requirements.txt
python data_preparation/prepare_dataset.py --dataset NYC --data-root data
python data_preparation/prepare_dataset.py --dataset TKY --data-root data
python data_preparation/prepare_dataset.py --dataset CA --data-root data
```

TKY also uses the original check-in archive to recover Foursquare category identifiers. The official hierarchy CSV is included in `data_preparation/resources/`. CA retains its original flat categories.

See the [data guide](data_preparation/DATASETS.md) for downloads, input files, and preprocessing commands.

Preference JSON files, POI SIDs, and user SIDs follow the existing workflow below.

---

<a id="required-inputs"></a>

## 📥 Required Inputs

### Text inputs

`Category Embedding/category_text2emb.py` reads `POI_category.csv` from the directory passed to `--root`.

```csv
poi_id,category
1,Dining and Drinking > Bar > Sports Bar
2,Dining and Drinking > Restaurant > French Restaurant
3,Dining and Drinking > Bar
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
test_50.csv
test_300.csv
POI_category.csv
poi_sid.csv
user_sid.csv
user_preference.json
user_preference_train.json
poi_user_counts.csv
```

Entity order and identifiers must remain consistent across interaction data, embeddings, category files, and SID files.

---

<a id="end-to-end-usage"></a>

## 🚀 End-to-End Usage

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

Edit the paths in `RQVAE/run.sh` and `RQVAE/run_poi_cf.sh`.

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
codebook sizes: [64, 64, 64]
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
0,<a_5><b_26><c_36>
```

```csv
user_id,sid
0,<A_42><B_42><C_32>
```

### Step 6: Resolve SID collisions

Collision resolution is applied to **both POI and user SIDs** before SFT. Collision groups are processed in their input CSV order, retaining the smallest entity ID in each group. Each remaining duplicate keeps its first two codes and receives an available final code from the original SIDs of its nearest neighbors in the **collaborative embedding space**. Only final-level codes observed in the input CSV are used, and every replacement is checked for global SID uniqueness. No additional token is appended, so SID length remains three.

#### POI example

```bash
python resolve_sid_collisions.py \
    --entity_type poi \
    --input_csv /path/to/your/poi_sid_raw.csv \
    --output_csv /path/to/your/poi_sid.csv \
    --embedding_path /path/to/your/poi_emb.npy
```

#### User example

```bash
python resolve_sid_collisions.py \
    --entity_type user \
    --input_csv /path/to/your/user_sid_raw.csv \
    --output_csv /path/to/your/user_sid.csv \
    --embedding_path /path/to/your/user_emb.npy
```

The POI command removes ID 0, following the original script's padding convention; user ID 0 is retained unless `--drop_id_zero` is specified. These examples assume that each CSV entity ID directly indexes its collaborative embedding row. If user SIDs retain zero-based row indices after `conca_user.py` removes the first embedding row, add `--embedding_index_offset 1` when using the original, unsliced `user_emb.npy`. This option only selects embedding rows; the final SID file must still use the same user IDs as the trajectory files.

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

<a id="sft-task-definitions"></a>

## 📝 SFT Task Definitions

| Task ID | Dataset class | Objective |
|---:|---|---|
| 1 | `POISeqSFTDataset` | Predict the next POI SID from the chronological POI history. |
| 4 | `POISid2CategorySFTDataset` | Map a POI SID to its category text. |
| 5 | `UserPreferenceSFTDataset` | Map a user SID to the user's time-category preference profile. |
| 6 | `Preference2UserSFTDataset` | Map a preference profile back to its user SID. |
| 7 | `POIUserCategory2SidSFTDataset` | Align POI, user, and category relations with the SID spaces. |
| 8 | `POISeq2PreferenceSFTDataset` | Infer a user preference profile from a POI trajectory. |
| 9 | `CPTUserTrajectoryDataset` | Align user SIDs with trajectory-level behavior. |

---

<a id="evaluation"></a>

## 📊 Evaluation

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

<a id="reproduction-checklist"></a>

## ✅ Reproduction Checklist

- Replace every `/path/to/your/...` placeholder.
- Preserve entity ordering across text files, embeddings, SID mappings, and trajectories.
- Use `1152` as the POI RQ-VAE input dimension.
- Use `2688` as the user RQ-VAE input dimension.
- Apply SID collision resolution to both POIs and users.
- Verify that `poi_sid.csv` and `user_sid.csv` contain globally unique SIDs.
- Load the Stage 1 checkpoint in Stage 2 and the Stage 2 checkpoint in Stage 3.
- Adjust `torchrun` GPU counts, ports, and batch sizes for the local machine.
- Exclude checkpoints, raw data, API keys, private paths, and experiment logs from the repository.

---

<a id="collaborative-encoder"></a>

## 🧠 Collaborative Encoder

STHGCN is used as the collaborative encoder. Its training procedure and hyperparameter configuration can be reproduced directly from the corresponding open-source implementation. Export its 128-dimensional POI and user representations, then start from the embedding-fusion step in this repository.

---

<a id="acknowledgements"></a>

## 🙏 Acknowledgements

We thank the authors and contributors of the following open-source projects for sharing their code and resources. Their work has been a valuable foundation for our implementation.

1. **[MiniOneRec](https://github.com/AkaliKong/MiniOneRec)**: Our implementation draws on its code framework.
2. **[ROS](https://github.com/amap-cvlab/Reasoning-Over-Space)**: Its data preprocessing pipeline is consistent with the one used in this work. Readers can follow its preprocessing instructions to prepare the data.
3. **[LLM4POI](https://github.com/neolifer/LLM4POI)**: Building on STHGCN, it provides a foundational data preprocessing pipeline for LLM-based POI recommendation.
4. **[STHGCN](https://github.com/alipay/Spatio-Temporal-Hypergraph-Model)**: We use STHGCN as our collaborative encoder, which can be reproduced following its repository. The repository also provides code for preprocessing the original datasets.
5. **[GNPR-SID](https://github.com/wds1996/GNPR-SID)**: A pioneering work on generative POI recommendation with semantic IDs. Our RQ-VAE codebook sizes follow its public implementation.

---

<a id="license"></a>

## 📄 License

Original code in this repository is released under the [MIT License](LICENSE). Third-party code, datasets, category resources, and pretrained models remain subject to their respective licenses and terms.

---

<a id="contact"></a>

## ✉️ Contact

For questions about the implementation, please [open an issue](https://github.com/yxhuang-Jade/AlignGPR/issues).

If you are interested in this work or would like to discuss it further, feel free to contact us at [yuxi.h.cs@gmail.com](mailto:yuxi.h.cs@gmail.com).

---

<a id="citation"></a>

## 📝 Citation

If you find this work useful, please consider citing our [paper](https://arxiv.org/abs/2611.41578):

```bibtex
@article{Huang2026AlignGPR,
  title={From Category to Venue: Progressive Category-Collaborative Semantics Aligned Generative {POI} Recommendation},
  author={Huang, Yuxi and Zhou, Silin and Zhao, Wenwen and Gao, Shen and Shang, Shuo},
  journal={arXiv preprint arXiv:2611.41578},
  year={2026}
}
```
