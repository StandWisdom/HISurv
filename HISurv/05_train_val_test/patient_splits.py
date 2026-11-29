"""Patient-level outer test folds and prespecified repeated holdouts."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


ROLES = ("train", "val", "test")


def digest(path):
    with Path(path).open("rb") as stream:
        checksum = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(block)
    return checksum.hexdigest()


def write_json(path, data):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def freeze_csv(path, data):
    contents = data.to_csv(index=False, lineterminator="\n").encode("utf-8")
    if path.exists():
        if path.read_bytes() != contents:
            raise ValueError(f"Locked file differs from planned contents: {path}")
    else:
        path.write_bytes(contents)


def eligible_patients(clinical):
    """Check the already selected patient/slide cohort."""
    required = ["case_id", "slide_id", "survival_days", "censorship"]
    frame = clinical[required].copy()
    frame["survival_days"] = pd.to_numeric(frame.survival_days)
    frame["censorship"] = pd.to_numeric(frame.censorship)
    if (
        frame.isna().any().any()
        or not frame.case_id.is_unique
        or not frame.slide_id.is_unique
        or not (np.isfinite(frame.survival_days) & (frame.survival_days > 0)).all()
        or set(frame.censorship) != {0, 1}
    ):
        raise ValueError("Expected one slide per patient, valid follow-up and binary censoring")
    return frame.set_index("case_id", drop=False).sort_index()


def audit_partition(patients, partition):
    coverage = Counter(case for role in ROLES for case in partition[role])
    if set(coverage) != set(patients.index) or set(coverage.values()) != {1}:
        raise ValueError("Expected full cohort coverage with zero patients shared across roles")
    result = {}
    for role in ROLES:
        rows = patients.loc[list(partition[role])]
        durations = rows.survival_days.to_numpy()
        event = rows.censorship.to_numpy() == 0
        admissible = event[:, None] & (
            (durations[:, None] < durations)
            | ((durations[:, None] == durations) & ~event)
        )
        if not (event.any() and (~event).any() and admissible.any()):
            raise ValueError(f"{role} needs events, censoring and a comparable survival pair")
        result[role] = {
            "patients": len(rows),
            "events": int(event.sum()),
            "censored": int((~event).sum()),
            "comparable_pairs": int(admissible.sum()),
        }
    return result


def split_pair(patients, development, test, seed):
    development = sorted(development)
    train, val = train_test_split(
        development, test_size=0.20, random_state=seed,
        stratify=patients.loc[development, "censorship"],
    )
    return {"train": sorted(train), "val": sorted(val), "test": sorted(test)}


def prepare_partitions(patients, split_dir, seed, outer_tests=None, repeats=0):
    split_dir.mkdir(parents=True, exist_ok=True)
    if outer_tests is None:
        outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        outer_tests = [
            list(patients.index[test]) for _, test in outer.split(patients, patients.censorship)
        ]
    coverage = Counter(case for test in outer_tests for case in test)
    if len(outer_tests) != 5 or set(coverage) != set(patients.index) or set(coverage.values()) != {1}:
        raise ValueError("Five outer test folds must cover every eligible patient exactly once")

    notes = {}

    def save_split(name, development, test, inner_seed, outer_seed=None):
        partition = split_pair(patients, development, test, inner_seed)
        path = split_dir / f"{name}.csv"
        counts = audit_partition(patients, partition)
        freeze_csv(path, pd.DataFrame({role: pd.Series(partition[role]) for role in ROLES}))
        notes[name] = {
            **counts, "inner_seed": inner_seed, "outer_seed": outer_seed, "sha256": digest(path)
        }

    for fold, test in enumerate(outer_tests):
        save_split(f"fold_{fold}", set(patients.index) - set(test), test, seed + fold + 1)

    seen = set()
    for repeat in range(repeats):
        outer_seed = seed + 1000 + 2 * repeat
        development, test = train_test_split(
            list(patients.index), test_size=0.20, random_state=outer_seed,
            stratify=patients.censorship,
        )
        if frozenset(test) in seen:
            raise ValueError("Prespecified repeated holdout seeds produced the same test membership")
        seen.add(frozenset(test))
        save_split(f"repeat_{repeat:02d}", development, test, outer_seed + 1, outer_seed)
    return notes


def read_partition(run, protocol, name):
    path = run / "splits" / f"{name}.csv"
    if digest(path) != protocol["splits"][name]["sha256"]:
        raise ValueError(f"Locked partition {name} changed")
    frame = pd.read_csv(path, dtype=str)
    return {role: frame[role].dropna().tolist() for role in ROLES}
