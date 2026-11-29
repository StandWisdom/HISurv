# HISurv

HISurv is a research codebase for survival prediction from histopathology whole-slide images (WSIs). It covers tissue patch extraction, UNI and HIPT feature extraction, regional feature aggregation, spatial graph construction, and patient-level survival evaluation.

## What is HISurv?

HISurv represents each slide as a graph of tissue regions. The workflow starts with patch coordinates and patch or regional embeddings, then builds a spatial graph for survival modeling. The training workflow uses patient-level splits, selects a checkpoint on the validation set, and evaluates that checkpoint on held-out patients.

## Installation

Use a Linux environment with Python 3.9. Install PyTorch and torchvision for your CUDA setup, together with PyTorch Geometric, OpenSlide and its Python bindings, timm, OpenCV, NumPy, pandas, SciPy, scikit-learn, h5py, Pillow, imageio, PyYAML, tqdm, Matplotlib, nmslib, NetworkX, and lifelines.

Run the following from the repository root before preprocessing, feature extraction, aggregation, or graph construction.

```bash
export PYTHONPATH="$PWD/shared:$PWD/03_aggregation${PYTHONPATH:+:$PYTHONPATH}"
```

Prepare your own slide files, cohort CSV, encoder weights, and stage-specific YAML configurations. The survival runner also requires a compatible model backend supplied separately. The file paths in the commands below are examples.

## Step 1. Data preparation and patch extraction

Run [`a_extract_patches.py`](01_patch_extraction/a_extract_patches.py) to identify tissue regions and export patch coordinates for each slide. Set the input and output roots with `path_base` and `out_base` in the YAML. Use `coords_only: true` to extract coordinates without exporting patch images.

```bash
python 01_patch_extraction/a_extract_patches.py --yml_opt_path "$PWD/configs/patches.yml"
```

## Step 2. Feature extraction

Both extractors use the slide files and the patch coordinates from Step 1.

| Script | Function | Main output |
| --- | --- | --- |
| [`b_extract_features.py`](02_feature_extraction/b_extract_features.py) | Extract UNI patch embeddings. Set `model_name: uni` and point `uni_model_path` to the directory containing `pytorch_model.bin`. | Patch embeddings and coordinates in per-slide `.pkl` files. |
| [`b_extract_features_lvl1.py`](02_feature_extraction/b_extract_features_lvl1.py) | Extract HIPT Level 1 tokens. Set `model_name: hipt_l1_extractor` and specify `ckpt_path_lvl1`. | Level 1 token features and coordinates for Level 2 aggregation. |

```bash
python 02_feature_extraction/b_extract_features.py --yml_opt_path "$PWD/configs/uni.yml"
python 02_feature_extraction/b_extract_features_lvl1.py --yml_opt_path "$PWD/configs/hipt_lvl1.yml"
```

## Step 3. Regional feature aggregation

- **UNI route.** [`train_self_supervised_aggregation.py`](03_aggregation/train_self_supervised_aggregation.py) trains a regional aggregator from UNI patch embeddings. For each evaluation fold, point `--feature_dir` to features from training patients only. The selected aggregator checkpoint is saved as `aggregator_best.pth`.
- **HIPT route.** [`c_aggregate_features_lvl2.py`](03_aggregation/c_aggregate_features_lvl2.py) reads the Level 1 features in `lvl1_feat_dir` and uses the weights specified by `ckpt_path_lvl2` to export regional embeddings and coordinates. Set `model_name: hipt_l2_aggregator`.

```bash
python 03_aggregation/train_self_supervised_aggregation.py \
  --feature_dir /path/to/fold_0/train_uni_features --save_dir /path/to/fold_0/aggregator

python 03_aggregation/c_aggregate_features_lvl2.py --yml_opt_path "$PWD/configs/hipt_lvl2.yml"
```

## Step 4. Super-patch graph construction

Run [`d_graph_Construction_Superpatch_extend_edge_local_cluster.py`](04_superpatch_graph/d_graph_Construction_Superpatch_extend_edge_local_cluster.py) to create super-patch nodes, build spatial edges, and write one PyTorch Geometric graph per slide. The script reads `<feature_path>/feature_<dataset>_<tile_size>_<feature_model>_dim_<feature_dim>/`. Set `use_aggregator: true` and `aggregator_model_path` to use a trained regional aggregator. Within a fold, use the same frozen aggregator for all partitions.

```bash
python 04_superpatch_graph/d_graph_Construction_Superpatch_extend_edge_local_cluster.py \
  --yml_opt_path "$PWD/configs/graph.yml"
```

## Step 5. Model training and validation

The cohort CSV contains one slide per patient with `case_id`, `slide_id`, `survival_days`, and `censorship` (`0` for an observed event, `1` for censoring). Use `eligible_patients()` and `prepare_partitions()` in [`patient_splits.py`](05_train_val_test/patient_splits.py) to validate the cohort and write patient-level train, validation, and test partitions to `splits/`. Store the returned split metadata under `splits` in the run directory’s `protocol.json`, together with `input_dim` and the survival backend settings under `survival`.

The `fit` phase in [`survival_train_test.py`](05_train_val_test/survival_train_test.py) reads the training and validation graphs and saves the validation-selected checkpoint under `release_fits/<split>/`.

```bash
python 05_train_val_test/survival_train_test.py fit \
  --run /path/to/run --split fold_0 --clinical /path/to/cohort.csv \
  --graphs /path/to/fold_0/train_val_graphs --backend /path/to/survival_backend
```

## Step 6. Held-out survival evaluation

Run the `test` phase with the same protocol, cohort CSV, and split. Supply the graph directory for the held-out patients. The script verifies the selected checkpoint and writes patient risk scores to `test_predictions.csv` and Harrell’s C-index to `test.json`.

```bash
python 05_train_val_test/survival_train_test.py test \
  --run /path/to/run --split fold_0 --clinical /path/to/cohort.csv \
  --graphs /path/to/fold_0/test_graphs --backend /path/to/survival_backend
```

[`summarize.py`](05_train_val_test/summarize.py) provides functions for concordance and paired bootstrap confidence intervals on aligned test predictions.

## Acknowledgements

The feature extraction workflows use the UNI and HIPT pathology foundation models.
