"""Rerun the PUMCH HIPT comparison with a discrete model-fitting and test phase."""

import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from patient_splits import digest, eligible_patients, prepare_partitions, read_partition, write_json


PROJECT = Path("/mnt/disk1/ljt/HIsurv/ECCV_code")
PATCH = PROJECT / "Patch-GCN-master_batch"
PUMCH = PROJECT / "CLAM_hierarchical/JBHI_external_validation/PUMCH"
REFERENCE = PUMCH / "PUMCH_UNI_HIPT_trainval80_20_20261011"
BASELINES = PUMCH / "PUMCH_HIPT_baselines_trainval80_20_20261011"
BENCHMARK = BASELINES / "benchmark.py"
CLINICAL = REFERENCE / "clinical_PUMCH100.csv"
RUN = PROJECT / "JBHI_revision_runs/R2_outer_test_20261124/PUMCH"
METHODS = ("hisurv", "attmil", "transmil", "patchgcn")
SPLIT_SEED = 20261124


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cohort():
    return eligible_patients(pd.read_csv(CLINICAL, dtype={"case_id": str, "slide_id": str}))


def prepare():
    patients = cohort()
    if len(patients) != 100 or int((patients.censorship == 0).sum()) != 68:
        raise ValueError("The fixed one-slide-per-patient 100-patient cohort has changed")
    reference = read_json(REFERENCE / "protocol.json")
    baseline = read_json(BASELINES / "protocol.json")
    graph_dir = Path(reference["hipt_graph_input"])
    aliases = read_json(BASELINES / "private_patient_aliases.json")
    if set(aliases) != set(patients.slide_id) or len(set(aliases.values())) != len(patients):
        raise ValueError("HIPT aliases do not match the fixed cohort")
    for slide, alias in aliases.items():
        if not (graph_dir / f"{slide}.pt").is_file() or not (BASELINES / "bags" / f"{alias}.pt").is_file():
            raise FileNotFoundError("Missing frozen HIPT asset for a member of the fixed cohort")

    sources = [
        CLINICAL, REFERENCE / "protocol.json", BASELINES / "protocol.json", BENCHMARK,
        BASELINES / "private_patient_aliases.json", BASELINES / "TransMIL_upstream.py",
        *[BASELINES / "code" / name for name in ("attmil_project.py", "patchgcn_project.py", "project_loss.py")],
        PATCH / "utils/core_utils.py", PATCH / "utils/core_funcs.py", PATCH / "datasets/wsi_dataset.py",
        PATCH / "models/model_patchgcn_batch.py", Path(__file__), Path(__file__).with_name("patient_splits.py"),
    ]
    test_lists = []
    slide_to_patient = patients.set_index("slide_id").case_id
    for fold in range(5):
        source = REFERENCE / "splits" / f"splits_{fold}.csv"
        comparison = BASELINES / "splits" / source.name
        left, right = (pd.read_csv(path, dtype=str) for path in (source, comparison))
        for role in ("train", "val"):
            if set(left[role].dropna()) != set(right[role].dropna()):
                raise ValueError("First-revision model and comparator folds differ")
        development, test = (left[role].dropna().tolist() for role in ("train", "val"))
        if len(development) != 80 or len(test) != 20 or len(set(development + test)) != 100:
            raise ValueError("Invalid first-revision outer memberships")
        test_lists.append(slide_to_patient.loc[test].tolist())
        sources += [source, comparison]

    RUN.mkdir(parents=True, exist_ok=True)
    path = RUN / "protocol.json"
    splits = prepare_partitions(patients, RUN / "splits", SPLIT_SEED, test_lists, repeats=20)
    protocol = {
        "cohort": "fixed 100-patient PUMCH PDAC cohort; within-cohort retraining",
        "methods": list(METHODS),
        "n_patients": 100,
        "n_events": 68,
        "roles": {"train": 64, "val": 16, "test": 20},
        "primary": "five original outer memberships; one stratified inner holdout per fold",
        "sensitivity": "20 prespecified stratified 64/16/20 holds; test patients can recur across repeats",
        "split_seed": SPLIT_SEED,
        "splits": splits,
        "survival": reference["survival"],
        "scheduler": baseline["scheduler"],
        "graph_dir": str(graph_dir),
        "source_sha256": {str(source): digest(source) for source in sources},
    }
    if path.exists() and read_json(path) != protocol:
        raise ValueError("An existing protocol cannot be replaced")
    write_json(path, protocol)
    print(json.dumps({"cohort": "PUMCH", "patients": len(patients), "primary_folds": 5,
                      "repeated_holdouts": 20, "roles": protocol["roles"], "status": "PREPARED"}))


def initialize(seed):
    sys.path[:0] = [str(PATCH), str(BASELINES / "vendor")]
    import torch

    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.mem_get_info()[0] < 10 * 1024**3:
        raise RuntimeError("Insufficient GPU memory for the configured PUMCH methods")
    torch.cuda.set_device(0)
    torch.cuda.set_per_process_memory_fraction(0.35)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def baseline_module():
    spec = importlib.util.spec_from_file_location("pumch_reference_benchmark", BENCHMARK)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def graph_args(root, settings, dimension=193):
    return SimpleNamespace(
        **settings, results_dir=str(root), input_dim=dimension, model_type="patchgcn",
        bag_loss="cox", edge_agg="spatial", resample=0, n_classes=4,
        log_data=False, early_stopping=True, gpu_ids=[0], num_workers=0, bar=False,
    )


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


def fit_baseline(method, train, val, protocol, root, benchmark):
    import torch

    settings = protocol["survival"]
    model = benchmark.build_model(method)
    bags = benchmark.Bags()
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings["lr"], weight_decay=settings["reg"])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, **protocol["scheduler"])
    loss_fn = benchmark.module("pumch_reference_loss", BASELINES / "code/project_loss.py").CoxPHLoss(settings["alpha_surv"])
    batch_size, accumulation = settings["batch_size"], settings["gc"]
    history = []
    best, stale = float("-inf"), 0
    for epoch in range(1, settings["max_epochs"] + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        order = torch.randperm(len(train)).tolist()
        for batch, offset in enumerate(range(0, len(train), batch_size), start=1):
            block = train.iloc[order[offset : offset + batch_size]]
            risk = benchmark.predict(model, method, bags, block.slide_id.tolist(), training=True)
            loss = loss_fn(
                S=risk,
                c=torch.as_tensor(block.censorship.to_numpy(), dtype=torch.float32, device="cuda"),
                event_time=torch.as_tensor(block.survival_days.to_numpy(), dtype=torch.float32, device="cuda"),
            )
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite Cox loss")
            (loss / accumulation).backward()
            if batch % accumulation == 0 or offset + batch_size >= len(train):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0, error_if_nonfinite=True)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
        _, ci = benchmark.evaluate(model, method, bags, val)
        if not np.isfinite(ci):
            raise ValueError("Nonfinite inner validation C-index")
        if ci > best:
            best, stale = ci, 0
            torch.save(model.state_dict(), root / "checkpoint.pt.tmp")
            (root / "checkpoint.pt.tmp").replace(root / "checkpoint.pt")
        else:
            stale += 1
        scheduler.step(ci)
        history.append({"epoch": epoch, "validation_cindex": ci})
        pd.DataFrame(history).to_csv(root / "epochs.csv", index=False)
        if stale >= settings["early_stopping_patience"] and epoch > 20:
            break
    return pd.DataFrame(history)


def verify_protocol():
    protocol = read_json(RUN / "protocol.json")
    for path, expected in protocol["source_sha256"].items():
        if digest(path) != expected:
            raise ValueError(f"Frozen source changed: {path}")
    return protocol


def verify_fit(root, protocol_sha):
    sealed = read_json(root / "fit.json")
    if sealed["protocol_sha256"] != protocol_sha or sealed["checkpoint_sha256"] != digest(root / "checkpoint.pt"):
        raise ValueError("Completed fit differs from its sealed protocol or checkpoint")
    return sealed


def worker(action, method, name):
    protocol = verify_protocol()
    protocol_sha = digest(RUN / "protocol.json")
    root = RUN / "fits" / name / method
    root.mkdir(parents=True, exist_ok=True)
    with (root / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        partitions = read_partition(RUN, protocol, name)
        patients = cohort()
        initialize(protocol["survival"]["seed"])
        benchmark = baseline_module()
        if action == "fit":
            if (root / "fit.json").exists():
                verify_fit(root, protocol_sha)
                return
            train, val = (patients.loc[partitions[role]] for role in ("train", "val"))
            history = (fit_hisurv(train, val, protocol, root) if method == "hisurv"
                       else fit_baseline(method, train, val, protocol, root, benchmark))
            best = history.loc[history.validation_cindex.idxmax()]
            write_json(root / "fit.json", {
                "method": method, "split": name, "epochs": len(history),
                "best_epoch": int(best.epoch), "validation_cindex": float(best.validation_cindex),
                "fit_patients": len(train), "validation_patients": len(val),
                "checkpoint_sha256": digest(root / "checkpoint.pt"), "protocol_sha256": protocol_sha,
            })
            return

        verify_fit(root, protocol_sha)
        test = patients.loc[partitions["test"]]
        test_path = root / "test_predictions.csv"
        if (root / "test.json").exists():
            if read_json(root / "test.json")["predictions_sha256"] != digest(test_path):
                raise ValueError("Outer test predictions changed")
            return
        evaluate_test(method, test, root, protocol, benchmark)


def evaluate_test(method, test, root, protocol, benchmark):
    import torch
    from lifelines.utils import concordance_index

    bags = benchmark.Bags()
    state = torch.load(root / "checkpoint.pt", map_location="cpu")
    if method == "hisurv":
        scores = graph_test_scores(test, root, protocol, state)
        predictions = pd.DataFrame([
            {"patient_id": bags.alias[row.slide_id], "risk": float(scores[row.slide_id]["risk"]),
             "time": float(row.survival_days), "event": int(row.censorship == 0)}
            for row in test.itertuples()
        ])
    else:
        model = benchmark.build_model(method)
        model.load_state_dict(state)
        predictions, _ = benchmark.evaluate(model, method, bags, test)
    if set(predictions.patient_id) != {bags.alias[slide] for slide in test.slide_id} or len(predictions) != len(test):
        raise ValueError("External partition coverage differs from the locked membership")
    if not np.isfinite(predictions.risk).all():
        raise ValueError("Nonfinite outer test risk")
    ci = concordance_index(predictions.time, -predictions.risk, predictions.event)
    path = root / "test_predictions.csv"
    predictions.sort_values("patient_id").to_csv(path, index=False)
    write_json(root / "test.json", {
        "test_cindex": float(ci), "test_patients": len(test),
        "test_events": int(predictions.event.sum()), "predictions_sha256": digest(path),
    })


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


def run(group):
    protocol = verify_protocol()
    prefix = "fold_" if group == "primary" else "repeat_"
    names = [name for name in protocol["splits"] if name.startswith(prefix)]
    log_dir = RUN / "logs"
    log_dir.mkdir(exist_ok=True)
    with (RUN / f"{group}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for phase in ("fit", "test"):
            for method in METHODS:
                for name in names:
                    if (RUN / "fits" / name / method / f"{phase}.json").exists():
                        continue
                    write_json(RUN / f"{group}_status.json", {
                        "status": "RUNNING", "phase": phase, "split": name,
                        "method": method, "pid": os.getpid(),
                    })
                    with (log_dir / f"{name}_{method}_{phase}.log").open("a") as log:
                        result = subprocess.run(
                            [sys.executable, "-u", __file__, phase, "--method", method, "--name", name],
                            stdout=log, stderr=subprocess.STDOUT, check=False,
                        )
                    if result.returncode:
                        write_json(RUN / f"{group}_status.json", {
                            "status": "FAILED", "phase": phase, "split": name,
                            "method": method, "returncode": result.returncode,
                        })
                        raise RuntimeError(f"Worker failed: {name} {method} {phase}")
        from summarize import summarize_pumch

        summarize_pumch(RUN, protocol, names, group)
        write_json(RUN / f"{group}_status.json", {"status": "COMPLETE", "splits": len(names), "methods": len(METHODS)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "primary", "sensitivity", "fit", "test"))
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--name")
    args = parser.parse_args()
    if args.action == "prepare":
        prepare()
    elif args.action in ("primary", "sensitivity"):
        run(args.action)
    else:
        if args.method is None or args.name is None:
            parser.error("--method and --name are required for a worker")
        worker(args.action, args.method, args.name)


if __name__ == "__main__":
    main()
