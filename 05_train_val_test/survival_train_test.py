"""Fit and evaluate HISurv on patient-level partitions using precomputed slide graphs.

The fit phase trains on the training split and selects a checkpoint on the
validation split. The test phase verifies the protocol, cohort and checkpoint
before scoring the held-out patients. Both phases require a compatible survival
backend supplied via --backend. See the repository README for its interface.
"""

import argparse
import fcntl
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from patient_splits import audit_partition, digest, eligible_patients, read_partition, write_json


def graph_args(root, settings, dimension):
    args = {**settings, "results_dir": str(root), "input_dim": dimension}
    return SimpleNamespace(**args)


def graph_split(frame, graph_dir):
    from datasets.wsi_dataset import Generic_Split

    split = Generic_Split(frame.reset_index(drop=True), str(graph_dir), "survival_days")
    if set(split.slide_data.slide_id) != set(frame.slide_id):
        raise ValueError("A locked patient did not reach the survival graph loader")
    return split


def strict_batch(data):
    from torch_geometric.data import Batch

    if any(row is None for row in data):
        raise ValueError("A locked patient has an unusable graph")
    return Batch.from_data_list(data)


def fit_hisurv(train, val, protocol, root):
    import torch
    from utils import core_utils
    from utils.utils_loss import CoxPHLoss

    args = graph_args(root, protocol["survival"], protocol.get("input_dim", 193))
    graph_dir = Path(protocol["graph_dir"])
    original_loader = core_utils.DataLoader
    original_validate = core_utils.validate_survival
    history = []

    def all_patient_loader(*args, **kwargs):
        kwargs.update(drop_last=False, collate_fn=strict_batch)
        return original_loader(*args, **kwargs)

    def validation(epoch, *args, **kwargs):
        stop, ci = original_validate(epoch, *args, **kwargs)
        if not np.isfinite(ci):
            raise ValueError("Nonfinite inner validation C-index")
        history.append({"epoch": epoch, "validation_cindex": float(ci)})
        pd.DataFrame(history).to_csv(root / "epochs.csv", index=False)
        return stop, ci

    core_utils.DataLoader = all_patient_loader
    core_utils.validate_survival = validation
    core_utils.get_loss = lambda _: CoxPHLoss(args.alpha_surv)
    core_utils.get_optim = lambda model, _: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.reg)
    native = root / "s_0_maxcindex_checkpoint.pt"
    if native.exists():
        native.unlink()
    val_risks, _, _ = core_utils.train(
        (graph_split(train, graph_dir), graph_split(val, graph_dir), None), args, bar=False
    )
    if set(val_risks) != set(val.slide_id) or not native.is_file():
        raise ValueError("Expected a selected checkpoint and complete inner validation predictions")
    native.replace(root / "checkpoint.pt")
    return pd.DataFrame(history)


def graph_test_scores(test, root, protocol, state):
    from torch.utils.data import DataLoader
    from utils.core_funcs import summary_survival
    from utils.utils import get_model

    args = graph_args(root, protocol["survival"], protocol.get("input_dim", 193))
    model = get_model(args).cuda()
    model.load_state_dict(state)
    data = graph_split(test, Path(protocol["graph_dir"]))
    loader = DataLoader(data, batch_size=args.batch_size, collate_fn=strict_batch)
    scores, _, _, count = summary_survival(model, loader, bar=False)
    if set(scores) != set(test.slide_id) or count != len(test):
        raise ValueError("Incomplete graph test inference")
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["fit", "test"])
    parser.add_argument("--run", type=Path, required=True, help="Root containing frozen splits/ and protocol.json")
    parser.add_argument("--split", required=True, help="Name of a frozen partition")
    parser.add_argument("--clinical", type=Path, required=True, help="Caller-owned cohort CSV")
    parser.add_argument("--graphs", type=Path, required=True, help="Caller-owned graph directory for this phase")
    parser.add_argument("--backend", type=Path, required=True, help="Directory containing the external survival backend (datasets, models and utils)")
    args = parser.parse_args()

    protocol_path = args.run / "protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if args.split not in protocol["splits"] or Path(args.split).name != args.split:
        raise ValueError("Unknown split")
    protocol_checksum = digest(protocol_path)
    membership = read_partition(args.run, protocol, args.split)
    patients = eligible_patients(pd.read_csv(args.clinical, dtype={"case_id": str, "slide_id": str}))
    audit_partition(patients, membership)
    provenance = {
        "protocol_sha256": protocol_checksum,
        "cohort_sha256": digest(args.clinical),
    }

    model_root = args.run / "release_fits" / args.split
    model_root.mkdir(parents=True, exist_ok=True)
    with (model_root / ".run.lock").open("a") as run_lock:
        fcntl.flock(run_lock, fcntl.LOCK_EX)
        run_phase(args, protocol, patients, membership, model_root, provenance)


def run_phase(args, protocol, patients, membership, model_root, provenance):
    state_path = model_root / "checkpoint.pt"
    seal_path = model_root / "fit.json"
    protocol["graph_dir"] = str(args.graphs.resolve(strict=True))
    sys.path.insert(0, str(args.backend.resolve(strict=True)))

    import torch

    if args.phase == "fit":
        if seal_path.exists() or state_path.exists():
            raise FileExistsError("Use the sealed fit for testing or choose a fresh output root.")
        seed = int(protocol["survival"]["seed"])
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        fit_hisurv(patients.loc[membership["train"]], patients.loc[membership["val"]], protocol, model_root)
        write_json(seal_path, {**provenance, "checkpoint_sha256": digest(state_path)})
        return

    seal = json.loads(seal_path.read_text(encoding="utf-8"))
    if seal != {**provenance, "checkpoint_sha256": digest(state_path)}:
        raise ValueError("Protocol, cohort or selected checkpoint differs from the sealed fit.")
    test_metadata = model_root / "test.json"
    if test_metadata.exists():
        raise FileExistsError("Test results already exist. Use a fresh output root to rerun.")

    from lifelines.utils import concordance_index

    test = patients.loc[membership["test"]].copy()
    state = torch.load(state_path, map_location="cpu")
    scores = graph_test_scores(test, model_root, protocol, state)
    risk = [float(scores[slide]["risk"]) for slide in test.slide_id]
    if not np.isfinite(risk).all():
        raise ValueError("Nonfinite held-out risks")
    outcomes = pd.DataFrame({
        "patient_id": test.case_id,
        "time": test.survival_days,
        "event": 1 - test.censorship,
        "risk": risk,
    })
    ci = float(concordance_index(outcomes.time, -outcomes.risk, outcomes.event))
    predictions_path = model_root / "test_predictions.csv"
    outcomes.to_csv(predictions_path, index=False)
    write_json(model_root / "test.json", {
        "test_cindex": ci,
        "test_patients": len(outcomes),
        "test_events": int(outcomes.event.sum()),
        "predictions_sha256": digest(predictions_path),
    })


if __name__ == "__main__":
    main()
