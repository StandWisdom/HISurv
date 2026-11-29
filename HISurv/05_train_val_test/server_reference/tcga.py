"""Audit TCGA inputs and rerun the HISurv arm with fold-local UNI aggregation."""

import argparse
from collections import Counter
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from patient_splits import digest, eligible_patients, freeze_csv, prepare_partitions, read_partition, write_json
from pumch import PATCH, PROJECT, fit_hisurv, graph_test_scores, initialize, read_json


ROOT = PROJECT / "JBHI_revision_runs/R2_outer_test_20261124/TCGA"
CLAM = PROJECT / "CLAM_hierarchical"
EXPERIMENTS = PROJECT / "JBHI_revision_experiments"
AGGREGATE = CLAM / "train_self_supervised_aggregation.py"
CONSTRUCT_GRAPH = CLAM / "d_graph_Construction_Superpatch_extend_edge_local_cluster.py"
SEEDED = EXPERIMENTS / "server_workflow/run_seeded_script.py"
FEATURES = {
    "PAAD": PROJECT / (
        "JBHI_revision_runs/PAAD/UNI_main_chain_20261003/assets/uni_features/"
        "feature_TCGA_PAAD_UNI_REVISION_256_uni_dim_1024"
    ),
    "BRCA": CLAM / "UNI_method/BRCA/feature_TCGA_BRCA_256_uni_dim_1024",
    "LGG": CLAM / "UNI_method/LGG/feature_TCGA_LGG_256_uni_dim_1024",
    "LUAD": CLAM / "UNI_method/LUAD/feature_TCGA-LUAD_256_uni_dim_1024",
    "COAD": CLAM / "UNI_method/COAD/feature_TCGA_COAD_256_uni_dim_1024",
}
LEGACY = {
    "PAAD": "PAAD_41_patient_nested_20260928",
    "BRCA": "BRCA_41_val_patient",
    "LGG": "TCGA_LGG_41",
    "LUAD": "TCGA_LUAD_5fold",
    "COAD": "TCGA_COAD_5fold",
}
PATIENT_ID = re.compile(r"^(TCGA-[A-Z0-9]{2}-[A-Z0-9]{4})", re.IGNORECASE)
EXTENSION = re.compile(r"\.(svs|ndpi|tiff|tif)$", re.IGNORECASE)
SEED = 20261124


def barcode(value):
    match = PATIENT_ID.match(str(value))
    return match.group(1).upper() if match else None


def select_cohort(name, feature_root):
    clinical_path = PATCH / "dataset_csv" / f"{name}.csv"
    clinical = pd.read_csv(clinical_path, dtype={"slide_id": str})
    clinical["slide_id"] = clinical.slide_id.astype(str).str.replace(EXTENSION, "", regex=True)
    clinical["case_id"] = clinical.slide_id.map(barcode)
    if clinical.case_id.isna().any():
        raise ValueError(f"Could not normalize a {name} TCGA patient barcode")
    clinical["survival_days"] = pd.to_numeric(clinical.survival_days, errors="coerce")
    clinical["censorship"] = pd.to_numeric(clinical.censorship, errors="coerce")
    valid = clinical[
        np.isfinite(clinical.survival_days)
        & (clinical.survival_days > 0)
        & clinical.censorship.isin([0, 1])
    ].copy()
    distinct = valid[["case_id", "survival_days", "censorship"]].drop_duplicates()
    valid = valid.loc[~valid.case_id.isin(distinct.loc[distinct.case_id.duplicated(), "case_id"])]
    present = {
        file.parent.name for file in feature_root.glob("*/20x.pkl")
        if file.is_file() and file.stat().st_size > 0
    }
    candidates = valid.loc[valid.slide_id.isin(present)]
    selected = candidates.sort_values("slide_id").drop_duplicates("case_id", keep="first")
    selected = selected[["case_id", "slide_id", "survival_days", "censorship"]].sort_values("case_id")
    return selected, clinical_path, {
        "clinical_inventory_patients": int(clinical.case_id.nunique()),
        "valid_survival_patients": int(valid.case_id.nunique()),
        "cached_feature_slides": len(present),
        "eligible_patients": len(selected),
        "eligible_events": int((selected.censorship == 0).sum()),
        "feature_root": str(feature_root),
    }


def eligible_outer_tests(name, cohort):
    directory = PATCH / "splits/5foldcv" / LEGACY[name]
    tests, sources = [], []
    for fold in range(5):
        source = directory / f"splits_{fold}.csv"
        if not source.is_file():
            return None, []
        previous = pd.read_csv(source, dtype=str)
        test_key = "test" if previous.get("test", pd.Series(dtype=str)).notna().any() else "val"
        development_columns = ["train", "val"] if test_key == "test" else ["train"]
        test = set(previous[test_key].dropna().map(barcode)) & cohort
        development = set(previous[development_columns].stack().map(barcode)) & cohort
        if development & test or development | test != cohort:
            return None, []
        tests.append(sorted(test))
        sources.append(source)
    occurrences = Counter(patient for fold in tests for patient in fold)
    if set(occurrences) != cohort or set(occurrences.values()) != {1}:
        return None, []
    return tests, sources


def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for name, features in FEATURES.items():
        selected, clinical_path, report = select_cohort(name, features)
        inventory[name] = report
        if len(selected) == 0:
            report["status"] = "WAITING_FOR_MATCHED_UNI_FEATURES"
            continue
        patients = eligible_patients(selected)
        run = ROOT / name
        run.mkdir(exist_ok=True)
        cohort_csv = run / "eligible_patients.csv"
        freeze_csv(cohort_csv, selected)
        prior, previous_sources = eligible_outer_tests(name, set(patients.index))
        splits = prepare_partitions(patients, run / "splits", SEED, prior)
        agg_yaml = CLAM / "configs/train_aggregator" / f"{name}_aggregator.yml"
        settings = yaml.safe_load(agg_yaml.read_text(encoding="utf-8"))
        settings.pop("feature_dir", None)
        settings.pop("save_dir", None)
        protocol = {
            "cohort": name,
            "scope": "HISurv arm on a feature-backed TCGA cohort; Table I comparators require configuration verification",
            "patient_selection": "One available UNI slide per eligible TCGA patient, lexicographic slide ID",
            "feature_root": str(features),
            "patient_counts": dict(report),
            "outer_assignment": "retained legacy patient memberships" if prior else "new event-stratified patient five-fold",
            "seed": SEED,
            "splits": splits,
            "aggregator": settings,
            "graph": {"radius": 4, "gridNum": 5, "cluster_num": 3},
            "survival": {
                "num_gcn_layers": 4, "batch_size": 4, "gc": 2, "max_epochs": 100,
                "early_stopping_patience": 30, "seed": 1, "lr": 0.0002, "reg": 0.0001,
                "alpha_surv": 0.0, "opt": "adamw",
            },
            "source_sha256": {str(file): digest(file) for file in [
                clinical_path, cohort_csv, agg_yaml, AGGREGATE, CONSTRUCT_GRAPH, SEEDED,
                Path(__file__), Path(__file__).with_name("patient_splits.py"), Path(__file__).with_name("pumch.py"),
                PATCH / "utils/core_utils.py", PATCH / "utils/core_funcs.py", PATCH / "datasets/wsi_dataset.py",
                *previous_sources,
            ]},
        }
        target = run / "protocol.json"
        if target.exists() and read_json(target) != protocol:
            raise ValueError(f"Locked {name} protocol differs")
        write_json(target, protocol)
        report["status"] = "HISURV_SPLITS_PREPARED"
        report["outer_assignment"] = protocol["outer_assignment"]
    write_json(ROOT / "asset_inventory.json", inventory)
    print(json.dumps(inventory))


def verify(run):
    protocol = read_json(run / "protocol.json")
    for source, expected in protocol["source_sha256"].items():
        if digest(source) != expected:
            raise ValueError(f"Frozen input changed: {source}")
    return protocol


def link_features(rows, feature_dir, source_dir):
    feature_dir.mkdir(parents=True, exist_ok=True)
    for slide in rows.slide_id:
        source = source_dir / slide / "20x.pkl"
        link = feature_dir / slide / "20x.pkl"
        if not source.is_file() or source.stat().st_size == 0:
            raise ValueError("A locked patient is missing their UNI feature")
        link.parent.mkdir(exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(source)
        if link.resolve() != source.resolve():
            raise ValueError("Feature symlink differs from the locked source")
    linked = {file.parent.name for file in feature_dir.glob("*/20x.pkl")}
    if linked != set(rows.slide_id):
        raise ValueError("Feature scope differs from the current model partition")


def run_original(script, config, stage, cwd):
    with (cwd / f"{stage}.log").open("a") as output:
        subprocess.run(
            [sys.executable, "-u", str(SEEDED), "--seed", "1", str(script), "--yml_opt_path", str(config)],
            cwd=cwd, check=True, stdout=output, stderr=subprocess.STDOUT,
        )


def aggregate(protocol, fold_root, train):
    root = fold_root / "aggregator"
    root.mkdir(exist_ok=True)
    checkpoint = root / "aggregator_best.pth"
    inputs = root / "training_features"
    link_features(train, inputs, Path(protocol["feature_root"]))
    complete = root / "complete.json"
    if complete.exists():
        if read_json(complete)["sha256"] != digest(checkpoint):
            raise ValueError("The sealed fold-local aggregator changed")
    else:
        config = root / "settings.yml"
        values = {**protocol["aggregator"], "feature_dir": str(inputs), "save_dir": str(root)}
        config.write_text(yaml.safe_dump(values), encoding="utf-8")
        run_original(AGGREGATE, config, "aggregate", root)
        write_json(complete, {"sha256": digest(checkpoint), "n_training_patients": len(train)})
    return checkpoint


def graph_assets(protocol, fold_root, phase, patients, checkpoint):
    root = fold_root / phase
    config_dir = root / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    dataset = f"TCGA_{protocol['cohort']}"
    graph = protocol["graph"]
    output = root / "graph_files_superpatch_extend_edge_local_cluster" / (
        f"graph_{dataset}_uni_1024_20x_radius{graph['radius']}_"
        f"gridnum{graph['gridNum']}_clnm{graph['cluster_num']}_aggregator"
    )
    if {file.stem for file in output.glob("*.pt") if file.stat().st_size > 0} == set(patients.slide_id):
        return output
    link_features(patients, root / f"feature_{dataset}_256_uni_dim_1024", Path(protocol["feature_root"]))
    config = config_dir / "graph.yml"
    values = {
        "feature_path": str(root), "save_path": str(root),
        "use_aggregator": True, "aggregator_model_path": str(checkpoint),
        "datasets": dataset, "tile_size": 256, "patch_mag": 20, "feature_model": "uni",
        "feature_dim": 1024, "aggregation_strategy": "aggregator", "workers": 1, "seed": 1, **graph,
    }
    config.write_text(yaml.safe_dump(values), encoding="utf-8")
    run_original(CONSTRUCT_GRAPH, config, "construct", root)
    if {file.stem for file in output.glob("*.pt") if file.stat().st_size > 0} != set(patients.slide_id):
        raise ValueError("Graph construction did not cover the current fold partition")
    return output


def worker(name, phase, split):
    run = ROOT / name
    protocol = verify(run)
    protocol_sha = digest(run / "protocol.json")
    membership = read_partition(run, protocol, split)
    patients = eligible_patients(pd.read_csv(run / "eligible_patients.csv", dtype={"case_id": str, "slide_id": str}))
    fold_root = run / "models" / split
    survival = fold_root / "survival"
    survival.mkdir(parents=True, exist_ok=True)
    configure = {"input_dim": 1024, "survival": protocol["survival"]}
    result_file = survival / f"{phase}.json"
    if result_file.exists():
        return
    initialize(protocol["survival"]["seed"])
    import torch

    if phase == "fit":
        train, val = (patients.loc[membership[role]] for role in ("train", "val"))
        aggregator = aggregate(protocol, fold_root, train)
        graph_dir = graph_assets(protocol, fold_root, "development", pd.concat([train, val]), aggregator)
        history = fit_hisurv(train, val, {**configure, "graph_dir": str(graph_dir)}, survival)
        selected = history.loc[history.validation_cindex.idxmax()]
        write_json(result_file, {
            "update": "fit_complete", "outer_split": split, "n_train": len(train), "n_val": len(val),
            "best_epoch": int(selected.epoch), "val_cindex": float(selected.validation_cindex),
            "epochs": len(history), "checkpoint_sha256": digest(survival / "checkpoint.pt"),
            "aggregator_sha256": digest(aggregator), "protocol_sha256": protocol_sha,
        })
    else:
        from lifelines.utils import concordance_index

        selection = read_json(survival / "fit.json")
        checkpoint = survival / "checkpoint.pt"
        aggregator = fold_root / "aggregator/aggregator_best.pth"
        if (
            selection["checkpoint_sha256"] != digest(checkpoint)
            or selection["aggregator_sha256"] != digest(aggregator)
            or selection["protocol_sha256"] != protocol_sha
        ):
            raise ValueError("The sealed survival model or aggregator changed")
        test = patients.loc[membership["test"]]
        graph_dir = graph_assets(protocol, fold_root, "test", test, aggregator)
        state = torch.load(checkpoint, map_location="cpu")
        scores = graph_test_scores(test, survival, {**configure, "graph_dir": str(graph_dir)}, state)
        predictions = pd.DataFrame({
            "patient_id": test.case_id,
            "time": test.survival_days,
            "event": 1 - test.censorship,
            "risk": [float(scores[slide]["risk"]) for slide in test.slide_id],
            "split": split,
        })
        if not np.isfinite(predictions.risk).all():
            raise ValueError("Nonfinite test risk")
        path = survival / "test_predictions.csv"
        predictions.to_csv(path, index=False)
        write_json(result_file, {
            "test_cindex": float(concordance_index(predictions.time, -predictions.risk, predictions.event)),
            "n_test": len(test), "test_events": int(predictions.event.sum()), "predictions_sha256": digest(path),
        })


def train_cohort(name):
    run = ROOT / name
    protocol = verify(run)
    logs = run / "logs"
    logs.mkdir(exist_ok=True)
    with (run / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for phase in ("fit", "test"):
            for split in protocol["splits"]:
                write_json(run / "status.json", {"status": "RUNNING", "phase": phase, "split": split, "pid": os.getpid()})
                with (logs / f"{split}_{phase}.log").open("a") as log:
                    result = subprocess.run(
                        [sys.executable, "-u", __file__, phase, "--cohort", name, "--split", split],
                        stdout=log, stderr=subprocess.STDOUT, check=False,
                    )
                if result.returncode:
                    write_json(run / "status.json", {
                        "status": "FAILED", "phase": phase, "split": split, "returncode": result.returncode,
                    })
                    raise RuntimeError(f"{name} {split} {phase} failed")
        predictions, scores = [], []
        for split in protocol["splits"]:
            survival = run / "models" / split / "survival"
            report = read_json(survival / "test.json")
            if digest(survival / "test_predictions.csv") != report["predictions_sha256"]:
                raise ValueError("A sealed outer prediction file changed")
            predictions.append(pd.read_csv(survival / "test_predictions.csv"))
            scores.append({"split": split, **report})
        combined = pd.concat(predictions, ignore_index=True)
        if not combined.patient_id.is_unique or len(combined) != protocol["patient_counts"]["eligible_patients"]:
            raise ValueError("Outer-test predictions do not cover each locked patient once")
        combined.to_csv(run / "test_oof_predictions.csv", index=False)
        pd.DataFrame(scores).to_csv(run / "test_fold_metrics.csv", index=False)
        write_json(run / "status.json", {"status": "COMPLETE", "method": "hisurv", "patients": len(combined)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "run", "fit", "test"))
    parser.add_argument("--cohort", choices=FEATURES)
    parser.add_argument("--split")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.cohort is None:
        parser.error("--cohort is required")
    elif args.action == "run":
        train_cohort(args.cohort)
    elif args.split is None:
        parser.error("--split is required")
    else:
        worker(args.cohort, args.action, args.split)
