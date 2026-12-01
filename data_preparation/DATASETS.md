# 📥 Data Preparation

We provide two ways to use the data: load the prepared CSV files, or regenerate them from the supplied `sample.csv` and identifier mappings. Preference JSON files, POI SIDs, and user SIDs remain part of the existing representation and training workflow.

> [!NOTE]
> **🧩 Sequence construction.** Our preprocessing follows [GNPR-SID](https://github.com/wds1996/GNPR-SID) and [Think2Go](https://github.com/zhuang999/Think2Go_KDD26), using a limit of 50 check-ins for training and 50 or 300 for evaluation. We have reproduced this pipeline and verified that its outputs match the data used in our experiments.

> [!TIP]
> **🔁 Alternative preprocessing.** You can also use the [ROS preprocessing pipeline](https://github.com/amap-cvlab/Reasoning-Over-Space#-1-dataset-preprocessing), which yields comparable recommendation performance in our experiments.

## 📦 Prepared data

Download the archives from the [data-v1 release](https://github.com/yxhuang-Jade/AlignGPR/releases/tag/data-v1) using the links below.

| Dataset | Prepared inputs | Source samples and mappings | Upstream files |
|---|---|---|---|
| NYC | [Prepared ZIP](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-NYC-prepared.zip) | [Source ZIP](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-NYC-source.zip) | [NYC CSVs](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-NYC-raw.zip) |
| TKY | [Prepared ZIP](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-TKY-prepared.zip) | [Source ZIP](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-TKY-source.zip) | [TKY TXT](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-TKY-raw.zip) |
| CA | [Prepared ZIP](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-CA-prepared.zip) | [Source ZIP](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-CA-source.zip) | [CA CSV](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-CA-raw.zip) · [Raw resources](https://github.com/yxhuang-Jade/AlignGPR/releases/download/data-v1/AlignGPR-CA-raw-resources.zip) |

Extract the selected archives into `data/` from the repository root. Each archive already contains its `prepared/`, `source/`, or `raw/` directory.

```bash
python -m zipfile -e /path/to/AlignGPR-NYC-prepared.zip data
```

```text
data/
  prepared/NYC/
    train.csv
    valid.csv
    test_50.csv
    test_300.csv
    POI_category.csv
    day_of_week_mapping.csv
    poi_user_counts.csv
  source/NYC/
    sample.csv
    poi_id_mapping.csv
    user_id_mapping.csv
    poi_category_mapping.csv
    row_order.csv
  raw/NYC/
    NYC_train.csv
    NYC_val.csv
    NYC_test.csv
  raw/TKY/
    dataset_TSMC2014_TKY.txt
  raw/CA/
    dataset_gowalla_ca_ne.csv
```

The same prepared and source layout is used for TKY and CA.

For CA, the upstream CSV is supplied separately from the larger Gowalla check-ins, POI metadata, and state boundaries used to create it. These additional raw resources are optional when using the supplied `sample.csv`.

| Dataset | Train | Validation | Test, 50 | Test, 300 | POI category rows |
|---|---:|---:|---:|---:|---:|
| NYC | 11,022 | 1,486 | 1,447 | 1,447 | 4,980 |
| TKY | 51,661 | 7,174 | 7,079 | 7,079 | 7,833 |
| CA | 36,374 | 3,744 | 2,864 | 2,864 | 9,690 |

### Connect the files to training and evaluation

| Existing argument or variable | Prepared file |
|---|---|
| `sft.py --train_file` | `data/prepared/NYC/train.csv` |
| `sft.py --eval_file` | `data/prepared/NYC/valid.csv` |
| `--poi_categories_csv` | `data/prepared/NYC/POI_category.csv` |
| `--poi_user_counts_csv` | `data/prepared/NYC/poi_user_counts.csv` |
| `evaluate.sh`: `TEST_CSV` | `data/prepared/NYC/test_50.csv` or `test_300.csv` |
| `evaluate.py --test_data_path` | The same selected test file. |

For category embeddings, set `--root` to the directory containing `POI_category.csv`. The category file needs only `poi_id,category`. Keep the existing SID and preference-file arguments in the training launchers.

## 🛠️ Regenerate the inputs

The preprocessing scripts run on CPU and do not require the LLM training environment.

```bash
pip install -r data_preparation/requirements.txt
python data_preparation/prepare_dataset.py --dataset NYC --data-root data
python data_preparation/prepare_dataset.py --dataset TKY --data-root data
python data_preparation/prepare_dataset.py --dataset CA --data-root data
```

Extract each dataset's source ZIP first. TKY also requires its original-check-in ZIP. The included Foursquare category table is read directly from `data_preparation/resources/`.

The entry point builds the date and category files, constructs the recommendation sequences, and calculates `poi_user_counts.csv`. The underlying scripts are `build_metadata.py` and `build_sequences.py`; their `--help` options allow separate execution and custom paths.

## 🔎 Starting from upstream data

The supplied `sample.csv` files are processed intermediate tables, not the original check-in datasets. To recreate them from upstream data, follow [STHGCN](https://github.com/alipay/Spatio-Temporal-Hypergraph-Model) or [LLM4POI](https://github.com/neolifer/LLM4POI). Some intermediate mappings can lose category identifiers or introduce encoding offsets, particularly for TKY. Use the original check-in records to recover each POI's category ID and name, then align them with the processed POI IDs.

## 🧾 A generated example

[Open the worked NYC example](examples/NYC.md) to inspect a complete input, its target, the category mapping, and the difference between the two test limits. The corresponding small CSV files are provided alongside the example.

