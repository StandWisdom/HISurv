"""Fold-wise Harrell C and matched patient bootstrap for locked test predictions."""

import numpy as np
import pandas as pd
from lifelines.utils import concordance_index

from patient_splits import digest, write_json


def score(group, methods):
    return np.array([
        concordance_index(group.time, -group[method], group.event) for method in methods
    ])


def paired_intervals(groups, methods, draws, seed):
    rng = np.random.default_rng(seed)
    replicates = []
    for _ in range(draws):
        try:
            sampled_scores = [
                score(group.iloc[rng.integers(len(group), size=len(group))], methods)
                for group in groups
            ]
        except ZeroDivisionError:
            continue
        replicates.append(np.mean(sampled_scores, axis=0))
    boot = np.asarray(replicates)
    if len(boot) < 0.95 * draws:
        raise ValueError("Too few valid bootstrap samples")
    return (
        np.quantile(boot, [0.025, 0.975], axis=0),
        np.quantile(boot[:, [0]] - boot[:, 1:], [0.025, 0.975], axis=0),
        len(boot),
    )


def summarize_pumch(run, protocol, names, group):
    from json import loads

    methods = protocol["methods"]
    all_predictions = []
    joined_groups = []
    for name in names:
        aligned = None
        for method in methods:
            root = run / "fits" / name / method
            predictions_path = root / "test_predictions.csv"
            test = loads((root / "test.json").read_text(encoding="utf-8"))
            if test["predictions_sha256"] != digest(predictions_path):
                raise ValueError("A locked test prediction file has changed")
            rows = pd.read_csv(predictions_path, dtype={"patient_id": str}).set_index("patient_id").sort_index()
            if not rows.index.is_unique or len(rows) != protocol["roles"]["test"]:
                raise ValueError("Expected a unique prediction per test patient")
            all_predictions.append(rows.assign(split=name, method=method).reset_index())
            metadata = rows[["time", "event"]]
            if aligned is None:
                aligned = metadata.copy()
            elif not aligned[["time", "event"]].equals(metadata):
                raise ValueError("Methods have different test patients or survival outcomes")
            aligned[method] = rows.risk
        joined_groups.append(aligned)

    if group == "primary":
        ids = [patient for aligned in joined_groups for patient in aligned.index]
        if len(set(ids)) != len(ids) or len(ids) != protocol["n_patients"]:
            raise ValueError("Primary OOF predictions must cover each patient once")
    fold_values = np.stack([score(aligned, methods) for aligned in joined_groups])
    deltas = fold_values[:, [0]] - fold_values[:, 1:]
    comparisons = [f"hisurv_minus_{method}" for method in methods[1:]]
    stats = pd.DataFrame(fold_values, columns=methods)
    stats.insert(0, "split", names)
    stats["n_test"] = [len(aligned) for aligned in joined_groups]
    stats["test_events"] = [int(aligned.event.sum()) for aligned in joined_groups]
    stats[comparisons] = deltas
    results = run / "results"
    results.mkdir(exist_ok=True)
    stats.to_csv(results / f"{group}_test_metrics.csv", index=False)
    pd.concat(all_predictions, ignore_index=True).to_csv(results / f"{group}_test_predictions.csv", index=False)
    summaries = [
        {
            "metric": col, "mean": float(stats[col].mean()), "sd": float(stats[col].std(ddof=1)),
            "min": float(stats[col].min()), "max": float(stats[col].max()),
        }
        for col in [*methods, *comparisons]
    ]
    report = {"analysis": group, "splits": len(names), "summaries": summaries}
    if group == "primary":
        c_intervals, diff_intervals, valid = paired_intervals(joined_groups, methods, 10000, 20261124)
        for row, interval in zip(summaries, np.concatenate([c_intervals, diff_intervals], axis=1).T):
            row.update(ci95_low=float(interval[0]), ci95_high=float(interval[1]))
        report.update(
            valid_bootstrap_draws=valid,
            interval_method="Paired patient bootstrap within each fixed outer fold, conditional on the fitted models. Nominal 95% intervals.",
        )
    else:
        report["interpretation"] = "Descriptive spread across repeated holdouts with overlapping patients."
    write_json(results / f"{group}_summary.json", report)
