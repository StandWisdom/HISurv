# HISurv

*Dual-Domain Collaborative Encoding: Integrating Global Context and Fine Resolution for Whole-Slide Pathology Representation and Cancer Survival Prediction*

HISurv estimates patient-level survival risk from histopathology whole-slide images (WSIs). It combines the morphology of individual tissue patches with the spatial relationships among regions across a slide.

## Method overview

A frozen pathology encoder represents each patch as a feature vector. In the UNI workflow, a Transformer learns regional representations by comparing intact and perturbed views of the same tissue region. HISurv then groups morphologically similar patches within local neighbourhoods and uses the trained Transformer to represent each group as a graph node. A graph neural network uses the spatial relationships between nodes to estimate a Cox risk score.

![HISurv framework showing patch encoding, self-supervised regional aggregation, and graph-based survival prediction](data/hisurv-framework.png)<br>
*Fig. 2. Overview of the Dual-Domain Collaborative Encoding framework.*

![Transformer aggregator architecture with positional embeddings, four encoder layers, global pooling, and an output projection](data/transformer-aggregator.png)<br>
*Fig. 3. Architecture of the Transformer regional aggregator.*

## Survival prediction and risk stratification

The study evaluated HISurv separately in five cohorts from The Cancer Genome Atlas (TCGA) using patient-level five-fold cross-validation. In each outer fold, the model used a training subset for fitting and an inner validation subset for checkpoint selection. Each patient contributed one outer-test prediction.

The study also evaluated 100 patients with pancreatic ductal adenocarcinoma at Peking Union Medical College Hospital (PUMCH). The models were trained and evaluated within this cohort using HIPT features. Each of the five primary splits included 64 patients for training, 16 for validation and 20 for testing.

![Kaplan–Meier curves for the high- and low-risk groups across five TCGA cohorts](data/tcga-survival-stratification.png)<br>
*Fig. 5. Kaplan–Meier curves for high- and low-risk groups in the five TCGA cohorts. The groups reflect the outer-test predictions reported in the manuscript.*

## Repository contents

| Directory | Purpose |
| --- | --- |
| [01_patch_extraction](01_patch_extraction/) | Identify tissue and extract patches or patch coordinates. |
| [02_feature_extraction](02_feature_extraction/) | Encode patches with UNI or HIPT Level 1. |
| [03_aggregation](03_aggregation/) | Train the UNI regional Transformer or aggregate HIPT Level 1 tokens with HIPT Level 2. |
| [04_superpatch_graph](04_superpatch_graph/) | Group patches and construct spatial graphs. |
| [05_train_val_test](05_train_val_test/) | Define patient partitions, run survival fitting and testing with an external backend, and calculate concordance statistics. |
| [shared](shared/) | Load slide data, initialise encoders and process tissue regions. |

The [study-specific scripts](05_train_val_test/server_reference/) document cohort selection, split assignments and experiment settings. They refer to the original computing environment and local study assets. The workflow below uses the entry points in the numbered directories.

## Setup

1. Use a Linux environment with Python 3.9.
2. Install PyTorch and torchvision for your CUDA setup, along with PyTorch Geometric, OpenSlide and its Python bindings, timm, OpenCV, NumPy, pandas, SciPy, scikit-learn, h5py, Pillow, imageio, PyYAML, tqdm, Matplotlib, nmslib, NetworkX, and lifelines.
3. Run the following from the repository root before preprocessing, feature extraction, aggregation, or graph construction.

```bash
export PYTHONPATH="$PWD/shared:$PWD/03_aggregation${PYTHONPATH:+:$PYTHONPATH}"
```

### Required inputs

- **Data and weights.** Supply the WSIs, patient-level survival data and weights for the selected pathology encoder.
- **Configuration.** The example commands assume that you have created the stage-specific YAML files under `$PWD/configs/` and a `protocol.json` in your run directory. The study configuration files are not bundled with this release.
- **Survival backend.** The `fit` and `test` commands require a separate model implementation. Pass its root directory to `--backend`. The [training and testing entry point](05_train_val_test/survival_train_test.py) imports the graph loader from `datasets.wsi_dataset`, training and evaluation routines from `utils.core_utils` and `utils.core_funcs`, the Cox loss from `utils.utils_loss`, and the model factory from `utils.utils`. This repository does not include that backend.

## Workflow

### 1. Prepare the cohort and extract patches

Prepare a cohort CSV with one slide per patient and the fields `case_id`, `slide_id`, `survival_days`, and `censorship` (0 for an observed event and 1 for censoring).

Use `eligible_patients()` in [patient_splits.py](05_train_val_test/patient_splits.py) to check the cohort. Pass the validated cohort, the path to the run directory’s `splits/` subdirectory and a seed to `prepare_partitions()`. The function accepts existing outer test assignments or generates five event-stratified folds. It checks that each patient appears in exactly one outer test fold and that the training, validation and test sets within each split are disjoint.

In `protocol.json`, store the returned partition metadata under `splits`. Set `input_dim` at the top level to match the graph node feature dimension and place the backend settings under `survival`.

Run [`a_extract_patches.py`](01_patch_extraction/a_extract_patches.py) to identify tissue regions and extract patch coordinates. Set the input and output roots with `path_base` and `out_base` in the YAML. Use `coords_only: true` to export coordinates without saving patch images.

```bash
python 01_patch_extraction/a_extract_patches.py --yml_opt_path "$PWD/configs/patches.yml"
```

### 2. Extract patch features

Choose the command for your encoder.

| Script | Input settings | Output |
| --- | --- | --- |
| [`b_extract_features.py`](02_feature_extraction/b_extract_features.py) | `model_name: uni` and `uni_model_path` pointing to the directory containing `pytorch_model.bin` | UNI patch embeddings and coordinates in per-slide `.pkl` files |
| [`b_extract_features_lvl1.py`](02_feature_extraction/b_extract_features_lvl1.py) | `model_name: hipt_l1_extractor` and `ckpt_path_lvl1` | HIPT Level 1 tokens and coordinates for Level 2 aggregation |

```bash
python 02_feature_extraction/b_extract_features.py --yml_opt_path "$PWD/configs/uni.yml"
python 02_feature_extraction/b_extract_features_lvl1.py --yml_opt_path "$PWD/configs/hipt_lvl1.yml"
```

### 3. Aggregate regional features

**UNI.** [Train the regional Transformer](03_aggregation/train_self_supervised_aggregation.py) with an InfoNCE objective. For each fold, point `--feature_dir` to a directory containing `<slide_id>/20x.pkl` for training patients only. The script splits regions from those patients into training and validation subsets and saves the checkpoint with the lowest validation loss as `aggregator_best.pth`.

```bash
python 03_aggregation/train_self_supervised_aggregation.py \
  --feature_dir /path/to/fold_0/train_uni_features --save_dir /path/to/fold_0/aggregator
```

**HIPT.** [`c_aggregate_features_lvl2.py`](03_aggregation/c_aggregate_features_lvl2.py) reads Level 1 features from `lvl1_feat_dir` and exports regional embeddings and coordinates. Set `model_name: hipt_l2_aggregator` and provide the weights at `ckpt_path_lvl2`.

```bash
python 03_aggregation/c_aggregate_features_lvl2.py --yml_opt_path "$PWD/configs/hipt_lvl2.yml"
```

### 4. Construct super-patch graphs

Run [`d_graph_Construction_Superpatch_extend_edge_local_cluster.py`](04_superpatch_graph/d_graph_Construction_Superpatch_extend_edge_local_cluster.py) to group patches and construct spatial edges. It reads features from `<feature_path>/feature_<dataset>_<tile_size>_<feature_model>_dim_<feature_dim>/` and produces one PyTorch Geometric graph per slide. For the UNI workflow, set `use_aggregator: true` and `aggregation_strategy: aggregator`. Point `aggregator_model_path` to the selected checkpoint. Use the same frozen aggregator for all partitions within the fold and separate graph directories for each fold.

```bash
python 04_superpatch_graph/d_graph_Construction_Superpatch_extend_edge_local_cluster.py \
  --yml_opt_path "$PWD/configs/graph.yml"
```

### 5. Fit and evaluate the survival model

The `fit` phase in [`survival_train_test.py`](05_train_val_test/survival_train_test.py) fits the model on training graphs and selects its checkpoint on the inner validation set. It saves the checkpoint under `release_fits/<split>/`.

```bash
python 05_train_val_test/survival_train_test.py fit \
  --run /path/to/run --split fold_0 --clinical /path/to/cohort.csv \
  --graphs /path/to/fold_0/train_val_graphs --backend /path/to/survival_backend
```

Run the `test` phase with the same protocol, cohort CSV, and split. Supply the graphs for the held-out patients. The script verifies the selected checkpoint and writes patient risk scores to `test_predictions.csv` and Harrell’s C-index to `test.json`.

```bash
python 05_train_val_test/survival_train_test.py test \
  --run /path/to/run --split fold_0 --clinical /path/to/cohort.csv \
  --graphs /path/to/fold_0/test_graphs --backend /path/to/survival_backend
```

### 6. Summarise out-of-fold predictions

Use [summarize.py](05_train_val_test/summarize.py) to calculate Harrell’s C-index. For paired comparisons, align the methods by patient within each outer test fold and check that follow-up times and event indicators agree. Place HISurv first in the method list to obtain differences in C-index relative to each comparator.

The bootstrap resamples patients within each fold and averages the fold-specific C-indices with equal weights. The resulting 95% percentile intervals are conditional on the fitted models.

For Figure 5, the reported analysis used training-derived risk thresholds for the corresponding outer test folds. The threshold calculation and Kaplan–Meier plotting scripts are outside this release.

## Acknowledgements

The feature extraction workflows use the UNI and HIPT pathology foundation models.
