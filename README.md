# Dual-Domain Collaborative Encoding (HISurv)

HISurv is the whole-slide survival prediction framework introduced in *Dual-Domain Collaborative Encoding: Integrating Global Context and Fine Resolution for Whole-Slide Pathology Representation and Cancer Survival Prediction*. It combines fine-resolution patch embeddings with regional spatial context to estimate patient-level survival risk from histopathology whole-slide images (WSIs).

The goals of this repository are to

- help researchers understand and reuse the dual-domain encoding workflow for histopathology WSIs.
- provide implementations for patch extraction, feature encoding, regional aggregation, and spatial graph construction.
- provide patient-level partitioning and evaluation scripts for survival prediction experiments.

## What is HISurv?

HISurv is a graph-based survival prediction framework trained in stages. A frozen pathology encoder produces patch embeddings. A Transformer aggregator learns regional representations from intact and perturbed patch sequences. Within each spatial sub-bag, HISurv groups patches by feature similarity and uses the pretrained aggregator to obtain a super-node embedding for each group. A spatial graph neural network then estimates a Cox risk score from the resulting super-patch graph.

![HISurv framework showing patch encoding, self-supervised regional aggregation, and graph-based survival prediction](data/hisurv-framework.png)<br>
*Fig. 2. Overview of the Dual-Domain Collaborative Encoding framework.*

## What can we do with HISurv?

HISurv can be used to study how regional spatial context affects survival risk ranking and stratification in histopathology. The manuscript reports patient-level outer five-fold evaluation on five TCGA cancer cohorts and a separate within-cohort evaluation on 100 patients from Peking Union Medical College Hospital (PUMCH).

![Kaplan–Meier curves for the high- and low-risk groups across five TCGA cohorts](data/tcga-survival-stratification.png)<br>
*Fig. 5. TCGA survival stratification from outer-test predictions using risk thresholds derived from the corresponding training patients.*

## How to build and use a HISurv model?

Prepare the WSIs, a patient-level cohort table, and the weights for the chosen pathology encoder. For the UNI workflow, train the regional aggregator on the training patients in each fold, then freeze it for graph construction. Fit the survival model and select its checkpoint using only the training and inner validation partitions. Evaluate that checkpoint on the held-out test patients.

![Transformer aggregator architecture with positional embeddings, four encoder layers, global pooling, and an output projection](data/transformer-aggregator.png)<br>
*Fig. 3. Architecture of the Transformer regional aggregator.*

### Installation

1. Use a Linux environment with Python 3.9.
2. Install PyTorch and torchvision for your CUDA setup, along with PyTorch Geometric, OpenSlide and its Python bindings, timm, OpenCV, NumPy, pandas, SciPy, scikit-learn, h5py, Pillow, imageio, PyYAML, tqdm, Matplotlib, nmslib, NetworkX, and lifelines.
3. Run the following from the repository root before preprocessing, feature extraction, aggregation, or graph construction.

```bash
export PYTHONPATH="$PWD/shared:$PWD/03_aggregation${PYTHONPATH:+:$PYTHONPATH}"
```

Prepare your slide files, encoder weights, and stage-specific YAML configurations. The survival training and testing entry point also requires a separately supplied model backend. The command paths below are examples.

### **Overview**

Directories `01_patch_extraction/` through `05_train_val_test/` follow the processing stages from WSI preparation to held-out evaluation. Shared data loaders and image processing utilities are under `shared/`.

### **Key Highlights**

- The UNI and HIPT feature extraction routes have separate entry points.
- The test command scores the checkpoint selected using the inner validation split.
- The evaluation helpers calculate Harrell’s C-index and paired within-fold bootstrap intervals from aligned patient predictions.

### **Step 1. Data Preparation and Patch Extraction**

#### 1) **Prepare the Cohort and Patient Partitions**

Prepare a cohort CSV with one slide per patient and the fields `case_id`, `slide_id`, `survival_days`, and `censorship` (0 for an observed event and 1 for censoring).

Use `eligible_patients()` and `prepare_partitions()` in [`patient_splits.py`](05_train_val_test/patient_splits.py) to validate the cohort and write patient-level train, validation, and test partitions. In the run directory’s `protocol.json`, store the returned metadata under `splits` and specify `input_dim` and the backend settings under `survival`.

#### 2) **Extract Patch Coordinates**

Run [`a_extract_patches.py`](01_patch_extraction/a_extract_patches.py) to identify tissue regions and extract patch coordinates. Set the input and output roots with `path_base` and `out_base` in the YAML. Use `coords_only: true` to export coordinates without saving patch images.

```bash
python 01_patch_extraction/a_extract_patches.py --yml_opt_path "$PWD/configs/patches.yml"
```

### **Step 2. Feature Extraction**

| Script | Input settings | Output |
| --- | --- | --- |
| [`b_extract_features.py`](02_feature_extraction/b_extract_features.py) | `model_name: uni` and `uni_model_path` pointing to the directory containing `pytorch_model.bin` | UNI patch embeddings and coordinates in per-slide `.pkl` files |
| [`b_extract_features_lvl1.py`](02_feature_extraction/b_extract_features_lvl1.py) | `model_name: hipt_l1_extractor` and `ckpt_path_lvl1` | HIPT Level 1 tokens and coordinates for Level 2 aggregation |

```bash
python 02_feature_extraction/b_extract_features.py --yml_opt_path "$PWD/configs/uni.yml"
python 02_feature_extraction/b_extract_features_lvl1.py --yml_opt_path "$PWD/configs/hipt_lvl1.yml"
```

### **Step 3. Regional Feature Aggregation**

- **UNI.** [`train_self_supervised_aggregation.py`](03_aggregation/train_self_supervised_aggregation.py) trains a Transformer aggregator from UNI patch embeddings using an InfoNCE objective. Provide the feature directory for the training patients of the current fold. The selected weights are saved as `aggregator_best.pth`.
- **HIPT.** [`c_aggregate_features_lvl2.py`](03_aggregation/c_aggregate_features_lvl2.py) reads Level 1 features from `lvl1_feat_dir` and exports regional embeddings and coordinates. Set `model_name: hipt_l2_aggregator` and provide the weights at `ckpt_path_lvl2`.

```bash
python 03_aggregation/train_self_supervised_aggregation.py \
  --feature_dir /path/to/fold_0/train_uni_features --save_dir /path/to/fold_0/aggregator

python 03_aggregation/c_aggregate_features_lvl2.py --yml_opt_path "$PWD/configs/hipt_lvl2.yml"
```

### **Step 4. Graph Construction and Survival Model Training**

#### 1) **Construct Super-Patch Graphs**

Run [`d_graph_Construction_Superpatch_extend_edge_local_cluster.py`](04_superpatch_graph/d_graph_Construction_Superpatch_extend_edge_local_cluster.py) to group patches and construct spatial edges. It reads features from `<feature_path>/feature_<dataset>_<tile_size>_<feature_model>_dim_<feature_dim>/` and produces one PyTorch Geometric graph per slide. To use a trained regional aggregator, set `use_aggregator: true` and supply `aggregator_model_path`. Use the same frozen aggregator for all partitions within the fold.

```bash
python 04_superpatch_graph/d_graph_Construction_Superpatch_extend_edge_local_cluster.py \
  --yml_opt_path "$PWD/configs/graph.yml"
```

#### 2) **Train the Survival Model**

The `fit` phase in [`survival_train_test.py`](05_train_val_test/survival_train_test.py) fits the model on training graphs and selects its checkpoint on the inner validation set. It saves the checkpoint under `release_fits/<split>/`.

```bash
python 05_train_val_test/survival_train_test.py fit \
  --run /path/to/run --split fold_0 --clinical /path/to/cohort.csv \
  --graphs /path/to/fold_0/train_val_graphs --backend /path/to/survival_backend
```

### **Step 5. Testing and Evaluation**

Run the `test` phase with the same protocol, cohort CSV, and split. Supply the graphs for the held-out patients. The script verifies the selected checkpoint and writes patient risk scores to `test_predictions.csv` and Harrell’s C-index to `test.json`.

```bash
python 05_train_val_test/survival_train_test.py test \
  --run /path/to/run --split fold_0 --clinical /path/to/cohort.csv \
  --graphs /path/to/fold_0/test_graphs --backend /path/to/survival_backend
```

### **Step 6. Statistical Analysis**

Use the functions in [`summarize.py`](05_train_val_test/summarize.py) to calculate Harrell’s C-index and paired bootstrap intervals from aligned outer-test predictions. Match the predictions by patient within each outer test fold before making paired comparisons.

---

## Acknowledgement

The feature extraction workflows use the UNI and HIPT pathology foundation models.
