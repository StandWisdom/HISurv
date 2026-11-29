"""Rebuild missing BRCA and COAD frozen UNI features from the archived TCGA slides."""

import argparse
import fcntl
import os
from pathlib import Path
import pickle
import subprocess
import sys

import numpy as np
import pandas as pd
import yaml

from patient_splits import digest, freeze_csv, write_json
import tcga


COHORTS = ("BRCA", "COAD")
NAS = Path("/mnt/nas/personal_data/LJT/TCGA_DATAS")
BASE = tcga.ROOT / "restore_uni"


def checked_symlink(path, target):
    if not path.is_symlink():
        path.symlink_to(target)
    if path.resolve() != target.resolve():
        raise ValueError("A staging path has a different source")


def run_script(script, config, root):
    path = root / "configs" / f"{script.stem}.yml"
    path.parent.mkdir(exist_ok=True)
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    with (root / f"{script.stem}.log").open("a") as log:
        subprocess.run(
            [sys.executable, "-u", str(script), "--yml_opt_path", str(path)],
            cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True,
        )


def raw_sources(name, legacy_coords):
    source = NAS / f"TCGA-{name}"
    clinical = pd.read_csv(tcga.PATCH / "dataset_csv" / f"{name}.csv")
    clinical["slide_id"] = clinical.slide_id.astype(str).str.replace(tcga.EXTENSION, "", regex=True)
    clinical["case_id"] = clinical.slide_id.map(tcga.barcode)
    clinical["survival_days"] = pd.to_numeric(clinical.survival_days, errors="coerce")
    clinical["censorship"] = pd.to_numeric(clinical.censorship, errors="coerce")
    valid = clinical[
        np.isfinite(clinical.survival_days) & (clinical.survival_days > 0)
        & clinical.censorship.isin([0, 1]) & clinical.case_id.notna()
    ].copy()
    outcomes = valid[["case_id", "survival_days", "censorship"]].drop_duplicates()
    conflicted = outcomes.loc[outcomes.case_id.duplicated(), "case_id"]
    files = {path.stem for path in source.glob("*.svs") if path.is_file()}
    valid = valid[~valid.case_id.isin(conflicted) & valid.slide_id.isin(files)].copy()
    valid["legacy_coordinates_available"] = [
        (legacy_coords / slide / "20x.pkl").is_file() for slide in valid.slide_id
    ]
    # Fix one slide per patient before any training or performance estimation.
    eligible = (
        valid.sort_values(["legacy_coordinates_available", "slide_id"], ascending=[False, True])
        .drop_duplicates("case_id").sort_values("case_id")
    )
    if eligible.empty:
        raise ValueError(f"No {name} raw slides matched survival records")
    return source, eligible[["case_id", "slide_id", "legacy_coordinates_available"]]


def coords(name, root):
    dataset = f"TCGA_{name}"
    coordinate_root = root / "OTSU" / f"{dataset}_256" / "patches"
    old = tcga.CLAM / "UNI_method" / name / "OTSU" / f"{dataset}_256" / "patches"
    source, selected = raw_sources(name, old)
    freeze_csv(root / "selected_for_extraction.csv", selected)
    raw = root / "raw"
    missing = root / "raw_missing_nonempty_coordinates"
    for directory in (raw, missing, coordinate_root):
        directory.mkdir(parents=True, exist_ok=True)
    for row in selected.itertuples():
        slide = f"{row.slide_id}.svs"
        checked_symlink(raw / slide, source / slide)
        destination = coordinate_root / row.slide_id / "20x.pkl"
        if destination.is_file() and destination.stat().st_size > 0:
            continue
        if destination.exists() or destination.is_symlink():
            archived = destination.with_name("20x.pkl.empty_before_recovery")
            if archived.exists() or archived.is_symlink():
                raise ValueError("A prior empty-coordinate repair needs inspection")
            destination.rename(archived)
        cached = old / row.slide_id / "20x.pkl"
        if cached.is_file() and cached.stat().st_size > 0:
            destination.parent.mkdir(exist_ok=True)
            checked_symlink(destination, cached)
        else:
            checked_symlink(missing / slide, source / slide)
    if any(not (coordinate_root / row.slide_id / "20x.pkl").is_file() for row in selected.itertuples()):
        template = tcga.CLAM / f"configs/a_get_patch_configs/UNI_TCGA_{name}_20x_256.yml"
        config = yaml.safe_load(template.read_text(encoding="utf-8"))
        config.update(
            path_base=str(missing), out_base=str(root), workers=4,
            coords_only=True, flat_slide_layout=True,
        )
        run_script(tcga.CLAM / "a_extract_patches.py", config, root)
    available = {path.parent.name for path in coordinate_root.glob("*/20x.pkl") if path.stat().st_size > 0}
    if available != set(selected.slide_id):
        raise ValueError(f"{name} coordinate coverage {len(available)}/{len(selected)}; review extraction logs")
    write_json(root / "coordinates.json", {
        "status": "COMPLETE", "patients": len(selected),
        "reused_coordinate_files": sum((coordinate_root / slide / "20x.pkl").is_symlink() for slide in selected.slide_id),
        "selected_sha256": digest(root / "selected_for_extraction.csv"),
    })


def extract(name, root):
    coords_report = tcga.read_json(root / "coordinates.json")
    selected_path = root / "selected_for_extraction.csv"
    if coords_report["selected_sha256"] != digest(selected_path):
        raise ValueError("Selection changed after coordinate preparation")
    selected = pd.read_csv(selected_path, dtype={"slide_id": str})
    dataset = f"TCGA_{name}"
    template = tcga.CLAM / f"configs/b_feature_configs/UNI_TCGA_{name}_20x.yml"
    config = yaml.safe_load(template.read_text(encoding="utf-8"))
    config.update(address_dir=str(root), out_feat_dir=str(root), wsi_dir=str(root / "raw"))
    run_script(tcga.CLAM / "b_extract_features.py", config, root)
    feature_dir = root / f"feature_{dataset}_256_uni_dim_1024"
    coordinate_dir = root / "OTSU" / f"{dataset}_256" / "patches"
    for slide in selected.slide_id:
        with (feature_dir / slide / "20x.pkl").open("rb") as stream:
            payload = pickle.load(stream)
        with (coordinate_dir / slide / "20x.pkl").open("rb") as stream:
            expected = np.asarray(pickle.load(stream)["coords"])
        values = np.asarray(payload["features"])
        if not len(expected) or values.shape != (len(expected), 1024) or not np.isfinite(values).all():
            raise ValueError(f"{name} feature shape or finiteness check failed")
        if not np.array_equal(payload["coords"], expected):
            raise ValueError(f"{name} feature and patch coordinates differ")
    write_json(root / "features.json", {
        "status": "COMPLETE", "patients": len(selected), "feature_dir": str(feature_dir),
        "uni_checkpoint_sha256": digest(tcga.CLAM / "Uni/pytorch_model.bin"),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("coords", "features", "prepare"))
    parser.add_argument("--cohort", choices=COHORTS)
    args = parser.parse_args()
    if args.action == "prepare":
        for name in COHORTS:
            path = BASE / name / "features.json"
            if path.exists():
                tcga.FEATURES[name] = Path(tcga.read_json(path)["feature_dir"])
        tcga.prepare()
        return
    if not args.cohort:
        parser.error("--cohort is required")
    root = BASE / args.cohort
    root.mkdir(parents=True, exist_ok=True)
    with (root / "restore.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        process = coords if args.action == "coords" else extract
        process(args.cohort, root)


if __name__ == "__main__":
    main()
