#!/usr/bin/env python3
"""Run source-matched cross-system transfer experiments (Table 3 & Appendix B.2).

Evaluates transfer from Li-ion sources (default: HUST and Stanford) to Na-ion,
Zn-ion, and CALB under in-domain shared-feature baseline (BL), frozen transfer
(FRZ), target-supervised fine-tuning (FT), and domain adaptation (DA).

For each source-target pair, shared features are defined as the intersection
between the source dataset's TrackFS-selected feature set (ranked by the source)
and the target dataset's available features. Source-matched Curves_S transfer
uses the matching Cycle-Patch curve backbone (default: CPLSTM).
"""

import argparse
import csv
import hashlib
import json
import os
import queue
import shlex
import statistics
import subprocess
import sys
import threading
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RESULT = REPO / "results/adaptation"
PYTHON = os.environ.get("PYTHON_BIN", sys.executable)
CURVE_ROOT = Path(os.environ.get("BATTERY_DATA_ROOT", "datasets"))
SEEDS = (2021, 42, 2024)
ALL_FEATURE_MODELS = (
    "Autoformer", "CNN", "DLinear", "GRU", "iTransformer",
    "LSTM", "MICN", "MLP", "PatchTST", "Transformer",
)
DEFAULT_FEATURE_MODELS = ("LSTM",)
DEFAULT_CURVE_MODEL = "CPLSTM"
SOURCES = {
    "HUST": REPO / "results/features/HUST",
    "Stanford": REPO / "results/features/Stanford",
    "MATR": REPO / "results/features/MATR",
    "SNL": REPO / "results/features/SNL",
    "Tongji": REPO / "results/features/Tongji",
    "HNEI": REPO / "results/features/HNEI",
    "MICH": REPO / "results/features/MICH",
}
DEFAULT_SOURCES = ("HUST", "Stanford")
TARGETS = {
    "naion": {
        "family": "NAion", "config_fallback": "NAion2024",
        "routes": {2021: ("NAion", REPO / "results/features/NA-ion"),
                   42: ("NAion42", REPO / "results/features/NA-ion"),
                   2024: ("NAion2024", REPO / "results/features/NA-ion")},
    },
    "znion": {
        "family": "ZN-ion", "config_fallback": "ZN-coin2024",
        "routes": {2021: ("ZN-coin", REPO / "results/features/ZN-coin"),
                   42: ("ZN-coin42", REPO / "results/features/ZN-coin"),
                   2024: ("ZN-coin2024", REPO / "results/features/ZN-coin")},
    },
    "calb": {
        "family": "CALB", "config_fallback": "CALB2024",
        "routes": {2021: ("CALB", REPO / "results/features/CALB"),
                   42: ("CALB42", REPO / "results/features/CALB"),
                   2024: ("CALB2024", REPO / "results/features/CALB")},
    },
}
TASK_FIELDS = (
    "task_id", "stage", "input_type", "model", "source_dataset",
    "target_dataset", "target_family", "target_root_path", "target_split_seed", "seed", "config_key", "feature_sha256",
    "baseline_task_id",
    "freeze_task_id", "checkpoint_root", "result_path", "log_path",
    "command", "status", "return_code",
)
METRICS = ("test_MAE", "test_RMSE", "test_MAPE", "test_acc_15pct", "test_acc_10pct")


def relative(path):
    return str(Path(path).resolve().relative_to(REPO)).replace("\\", "/")


def read_ranked_features(path, allowed=None):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    features = [row["feature"].strip() for row in rows]
    if len(features) != len(set(features)):
        raise ValueError(f"Invalid ranking: {path}")
    return [feature for feature in features if allowed is None or feature in allowed]


def feature_hash(features):
    return hashlib.sha256(",".join(features).encode()).hexdigest()


def shared_columns(root):
    common = None
    for path in sorted(root.rglob("*.csv")):
        if path.name not in {"feature_importance.csv", "selected_features.csv"}:
            with path.open(encoding="utf-8-sig", newline="") as handle:
                columns = set(next(csv.reader(handle)))
            common = columns if common is None else common & columns
    if common is None:
        raise FileNotFoundError(f"No feature CSV under {root}")
    return common


def target_route(target_key, seed):
    return TARGETS[target_key]["routes"][seed]


def feature_entry(manifest, source, target_key):
    return manifest["source_targets"][source][target_key]


def source_ranking_path(source, use_selected):
    report_dir = REPO / f"results/feature_reports/trackfs/liion/{source}"
    selected = report_dir / "selected_features.csv"
    importance = report_dir / "feature_importance.csv"
    if use_selected and selected.is_file():
        return selected
    return importance


def load_or_create_manifest(path, sources, topk):
    source_headers = {name: shared_columns(SOURCES[name]) for name in sources}
    if path.exists():
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if (manifest.get("version") != 5 or manifest.get("sources") != list(sources)
                or manifest.get("topk") != topk):
            raise ValueError(f"Existing manifest does not match selected sources/top-k design: {path}")
    else:
        source_targets = {source: {} for source in sources}
        for key, target in TARGETS.items():
            target_headers = {seed: shared_columns(target_route(key, seed)[1]) for seed in SEEDS}
            target_common = set.intersection(*target_headers.values())
            for source, source_columns in source_headers.items():
                ranking = source_ranking_path(source, use_selected=(topk is None))
                ranked = read_ranked_features(ranking, source_columns & target_common)
                available = len(ranked)
                if topk is None:
                    ready = available > 0
                    features = ranked
                    reason = "" if ready else "no shared features between source TrackFS set and target"
                else:
                    ready = available >= topk
                    features = ranked[:topk] if ready else []
                    reason = "" if ready else (
                        f"requested Top-{topk}, but only {available} source-ranked shared features are available")
                source_targets[source][key] = {
                    "ranking_source": source,
                    "max_available_shared": available,
                    "n_features": len(features),
                    "status": "ready" if ready else "skipped",
                    "skip_reason": reason,
                    "ranking_file": relative(ranking),
                    "feature_columns": features,
                    "sha256": feature_hash(features) if ready else "",
                    "target_split_roots": {str(seed): relative(root) for seed, (_, root) in target["routes"].items()},
                }
        manifest = {
            "version": 5,
            "selection_rule": "source TrackFS-ranked feature set intersected with target feature set",
            "sources": list(sources), "topk": topk, "seeds": list(SEEDS),
            "source_targets": source_targets,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    for source, source_columns in source_headers.items():
        for key, target in TARGETS.items():
            entry = feature_entry(manifest, source, key)
            features = entry["feature_columns"]
            if entry["status"] == "skipped":
                print(f"[SKIP] {source} -> {key} features: {entry['skip_reason']}")
                continue
            if not features or feature_hash(features) != entry["sha256"]:
                raise ValueError(f"Manifest integrity check failed for {source} -> {key}")
            target_headers = {f"{key}:{seed}": shared_columns(root) for seed, (_, root) in target["routes"].items()}
            for name, columns in {source: source_columns, **target_headers}.items():
                missing = sorted(set(features) - columns)
                if missing:
                    raise ValueError(f"{name} is missing {source} -> {key} shared features: {missing}")
    return manifest


def config_key(model, dataset, fallback=None):
    data = json.loads((REPO / f"configs/{model}_best_hparams.json").read_text(encoding="utf-8"))
    if dataset in data:
        return dataset
    if fallback and fallback in data:
        return fallback
    raise ValueError(f"configs/{model}_best_hparams.json has no config for {dataset!r} or fallback {fallback!r}")


def load_curve_hparams(curve_model):
    path = REPO / f"configs/{curve_model}_best_hparams.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing curve hyperparameter config: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or any(isinstance(v, dict) for v in data.values()):
        raise ValueError(f"Curve hyperparameter config must be a flat JSON object: {path}")
    return data


def validate_inputs(sources, input_types, feature_models, curve_model):
    if "features" in input_types:
        for model in feature_models:
            path = REPO / f"configs/{model}_best_hparams.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            missing = sorted(set(sources) - set(data))
            if missing:
                raise ValueError(f"{path} is missing config keys: {missing}")
            for target in TARGETS.values():
                config_key(model, target["config_fallback"], target["config_fallback"])
    if "curves" in input_types:
        load_curve_hparams(curve_model)
    for path in (REPO / "run_main.py", REPO / "scripts/finetune_feature.py", REPO / "scripts/DA_feature.py"):
        if not path.is_file():
            raise FileNotFoundError(path)


def require_cuda():
    check = subprocess.run(
        [PYTHON, "-c", "import torch; print(int(torch.cuda.is_available()))"],
        cwd=REPO, capture_output=True, text=True,
    )
    if check.returncode != 0 or check.stdout.strip() != "1":
        detail = check.stderr.strip() or f"torch.cuda.is_available()={check.stdout.strip()!r}"
        raise RuntimeError(f"CUDA-enabled PyTorch is required before starting experiments: {detail}")


def add(command, name, value):
    command.extend((name, str(value)))


def run_main_command(stage, input_type, model, source, target_key, seed, manifest, task_id, result_path, checkpoint_root):
    target, target_root = target_route(target_key, seed)
    is_freeze = stage == "freeze"
    dataset = source if is_freeze else target
    root = SOURCES[source] if is_freeze else target_root
    command = [PYTHON, "run_main.py"]
    common = {
        "--model": model, "--dataset": dataset, "--data": "Dataset_original",
        "--task_type": "early_prediction", "--seed": seed, "--is_training": 1,
        "--batch_type": task_id, "--model_comment": task_id,
        "--results_root": relative(result_path), "--checkpoints": relative(checkpoint_root),
    }
    for name, value in common.items():
        add(command, name, value)
    if is_freeze:
        add(command, "--target_dataset", target)
        add(command, "--target_root_path", relative(target_root) if input_type == "features" else str(CURVE_ROOT))
        add(command, "--transfer_source_type", "liion")
        add(command, "--transfer_target_type", target_key)
        add(command, "--transfer_input_type", input_type)

    if input_type == "features":
        features = feature_entry(manifest, source, target_key)["feature_columns"]
        for name, value in (
            ("--seq_len", 1), ("--pred_len", 5000), ("--early_cycle_threshold", 100),
            ("--charge_discharge_length", 300), ("--train_epochs", 100), ("--patience", 5),
        ):
            add(command, name, value)
        add(command, "--feature_type", "extracted_features")
        add(command, "--root_path", relative(root))
        add(command, "--n_selected", -1)
        add(command, "--feature_columns", ",".join(features))
        add(command, "--config", f"configs/{model}_best_hparams.json")
        add(command, "--config_dataset", config_key(
            model, dataset, TARGETS[target_key]["config_fallback"] if not is_freeze else None))
        add(command, "--enc_in", len(features))
        add(command, "--dec_in", len(features))
        add(command, "--c_out", len(features))
    else:
        add(command, "--feature_type", "curve")
        add(command, "--root_path", str(CURVE_ROOT))
        for key, value in load_curve_hparams(model).items():
            add(command, f"--{key}", value)
    return command


def freeze_id(input_type, model, source, target, seed):
    return f"freeze__{input_type}__{source}__to__{target}__{model}__s{seed}"


def baseline_id(input_type, model, source, target_key, target, seed, manifest):
    if input_type == "curves":
        return f"baseline__curves__{target}__{model}__s{seed}"
    digest = feature_entry(manifest, source, target_key)["sha256"][:12]
    return f"baseline__features__{source}__{TARGETS[target_key]['family']}__{digest}__{model}__s{seed}"


def locate_freeze_checkpoint(input_type, task_id, dry_run):
    root = RESULT / "freeze" / input_type / "checkpoints" / task_id
    matches = sorted(root.rglob("args.json"), key=lambda path: path.stat().st_mtime)
    if dry_run:
        return root / "<freeze_checkpoint>"
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one freeze checkpoint for {task_id}, found {len(matches)} under {root}")
    checkpoint = matches[0].parent
    if not any((checkpoint / name).exists() for name in ("model.safetensors", "pytorch_model.bin")):
        raise FileNotFoundError(f"Model weights missing in {checkpoint}")
    return checkpoint


def make_task(stage, input_type, model, source, target_key, seed, manifest, dry_run, ft_epochs, da_epochs):
    target, target_root = target_route(target_key, seed)
    feature = feature_entry(manifest, source, target_key) if input_type == "features" else None
    baseline_task = baseline_id(input_type, model, source, target_key, target, seed, manifest)
    task_id = (baseline_task if stage == "baseline"
               else freeze_id(input_type, model, source, target, seed) if stage == "freeze"
               else f"{stage}__{input_type}__{source}__to__{target}__{model}__s{seed}")
    base = RESULT / stage / input_type
    result_path = base / "results" / task_id
    checkpoint_root = base / "checkpoints" / task_id
    log_path = base / "logs" / f"{task_id}.log"
    frozen_id = "" if stage in {"baseline", "freeze"} else freeze_id(input_type, model, source, target, seed)
    if stage in {"baseline", "freeze"}:
        command = run_main_command(stage, input_type, model, source, target_key, seed,
                                   manifest, task_id, result_path, checkpoint_root)
    else:
        frozen = locate_freeze_checkpoint(input_type, frozen_id, dry_run)
        module = "scripts.finetune_feature" if stage == "finetune" else "scripts.DA_feature"
        command = [PYTHON, "-m", module, "--args_path", str(frozen),
                   "--checkpoints", relative(checkpoint_root), "--seed", str(seed),
                   "--train_epochs", str(ft_epochs if stage == "finetune" else da_epochs),
                   "--patience", "5", "--model_comment", task_id,
                   "--results_csv", relative(result_path / "result.csv")]
        if stage == "da":
            command.extend(("--DA_weight", "1.0"))
    task_config_key = (model if input_type == "curves" else config_key(
        model, source if stage != "baseline" else target,
        TARGETS[target_key]["config_fallback"] if stage == "baseline" else None))
    return {
        "task_id": task_id, "stage": stage, "input_type": input_type, "model": model,
        "source_dataset": (source if stage != "baseline" else
                           f"baseline:{source}:{feature['sha256'][:12]}" if input_type == "features" else TARGETS[target_key]["family"]),
        "target_dataset": target, "target_family": TARGETS[target_key]["family"],
        "target_root_path": relative(target_root), "target_split_seed": str(seed), "seed": str(seed),
        "config_key": task_config_key,
        "feature_sha256": feature["sha256"] if feature else "",
        "baseline_task_id": baseline_task if input_type == "features" else "",
        "freeze_task_id": frozen_id, "checkpoint_root": relative(checkpoint_root),
        "result_path": relative(result_path), "log_path": relative(log_path),
        "command": shlex.join(command), "status": "planned", "return_code": "",
        "_command": command,
    }


def build_tasks(stage, manifest, sources, dry_run, ft_epochs, da_epochs,
                feature_models, curve_model, input_types=("features", "curves")):
    tasks = []
    for input_type, models in (("features", feature_models), ("curves", (curve_model,))):
        if input_type not in input_types:
            continue
        if input_type == "features":
            combinations = [(source, key) for source in sources for key in TARGETS
                            if feature_entry(manifest, source, key)["status"] == "ready"]
        elif stage == "baseline":
            combinations = [("", key) for key in TARGETS]
        else:
            combinations = [(source, key) for source in sources for key in TARGETS]
        seen = set()
        for source, target_key in combinations:
            for model in models:
                for seed in SEEDS:
                    task = make_task(stage, input_type, model, source, target_key, seed,
                                     manifest, dry_run, ft_epochs, da_epochs)
                    if task["task_id"] not in seen:
                        tasks.append(task)
                        seen.add(task["task_id"])
    return tasks


def write_tasks(tasks, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=TASK_FIELDS)
        writer.writeheader()
        writer.writerows({key: task.get(key, "") for key in TASK_FIELDS} for task in tasks)


def execute_tasks(tasks, gpus, tasks_per_gpu):
    work = queue.Queue()
    for task in tasks:
        work.put(task)
    lock = threading.Lock()

    def worker(gpu):
        while True:
            try:
                task = work.get_nowait()
            except queue.Empty:
                return
            log_path = REPO / task["log_path"]
            log_path.parent.mkdir(parents=True, exist_ok=True)
            (REPO / task["result_path"]).mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update({"CUDA_VISIBLE_DEVICES": gpu, "WANDB_MODE": "disabled", "PYTHONIOENCODING": "utf-8"})
            with log_path.open("w", encoding="utf-8") as log:
                log.write(f"Command: {task['command']}\nGPU: {gpu}\n")
                log.flush()
                completed = subprocess.run(task["_command"], cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT)
            task["return_code"] = str(completed.returncode)
            task["status"] = "success" if completed.returncode == 0 else "failed"
            with lock:
                print(f"[{task['status']}] gpu={gpu} {task['task_id']}", flush=True)
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=False)
               for gpu in gpus for _ in range(tasks_per_gpu)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    return all(task["status"] == "success" for task in tasks)


def task_result(task):
    root = REPO / task["result_path"]
    paths = [root / "result.csv"] if (root / "result.csv").exists() else list(root.rglob("*_results.csv"))
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle))
        matches = [row for row in rows if row.get("batch_type", task["task_id"]) == task["task_id"]]
        if matches:
            return matches[-1]
    return None


def summarize(tasks, output):
    grouped = {}
    for task in tasks:
        key = (task["stage"], task["input_type"], task["model"],
               task["source_dataset"], task["target_family"])
        row = task_result(task)
        if row:
            grouped.setdefault(key, []).append((int(task["seed"]), row))
        else:
            grouped.setdefault(key, [])
    fields = ["stage", "input_type", "model", "source_dataset", "target_family",
              "n_seeds", "expected_seeds", "status", "seeds"]
    fields += [f"{metric}_{suffix}" for metric in METRICS for suffix in ("mean", "std")]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for key, results in sorted(grouped.items()):
            row = dict(zip(fields[:5], key))
            unique = {seed: values for seed, values in results}
            row.update(n_seeds=len(unique), expected_seeds=3,
                       status="complete" if len(unique) == 3 else "incomplete",
                       seeds=";".join(map(str, sorted(unique))))
            for metric in METRICS:
                values = [float(values[metric]) for values in unique.values() if values.get(metric, "") != ""]
                complete = len(unique) == 3 and len(values) == 3
                row[f"{metric}_mean"] = statistics.fmean(values) if complete else ""
                row[f"{metric}_std"] = statistics.stdev(values) if complete else ""
            writer.writerow(row)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("baseline", "freeze", "finetune", "da", "all"), default="all")
    parser.add_argument("--input-type", choices=("all", "features", "curves"), default="all")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--gpus", default=os.environ.get("GPUS", "0"))
    parser.add_argument("--tasks-per-gpu", type=int, default=int(os.environ.get("TASKS_PER_GPU", "1")))
    parser.add_argument("--ft-epochs", type=int, default=int(os.environ.get("FT_EPOCHS", "50")))
    parser.add_argument("--da-epochs", type=int, default=int(os.environ.get("DA_EPOCHS", "100")))
    parser.add_argument("--topk", type=int, default=None,
                        help="Optional fixed Top-K cap on source-ranked shared features; "
                             "if omitted, uses the full intersection of the source TrackFS-selected set and target features.")
    parser.add_argument("--sources", default=None,
                        help="Comma-separated Li-ion sources; default: HUST,Stanford")
    parser.add_argument("--models", default=None,
                        help="Comma-separated feature backbones; default: LSTM")
    parser.add_argument("--curve-model", default=DEFAULT_CURVE_MODEL,
                        help="Source-matched Curves_S backbone; default: CPLSTM")
    return parser.parse_args()


def selected_list(value, default, allowed, flag_name):
    if value is None:
        return default
    names = tuple(item.strip() for item in value.split(","))
    if not names or any(not name for name in names):
        raise ValueError(f"{flag_name} must be a non-empty comma-separated list")
    unknown = sorted(set(names) - set(allowed))
    if unknown:
        raise ValueError(f"Unknown {flag_name} entries: {unknown}; choices: {', '.join(allowed)}")
    if len(set(names)) != len(names):
        raise ValueError(f"{flag_name} must not contain duplicates")
    return names


def main():
    args = parse_args()
    if args.tasks_per_gpu < 1:
        raise ValueError("--tasks-per-gpu must be positive")
    input_types = ("features", "curves") if args.input_type == "all" else (args.input_type,)
    if "features" in input_types and args.topk is not None and args.topk < 1:
        raise ValueError("--topk must be positive")
    sources = selected_list(args.sources, DEFAULT_SOURCES, tuple(SOURCES), "--sources")
    feature_models = selected_list(args.models, DEFAULT_FEATURE_MODELS, ALL_FEATURE_MODELS, "--models")
    top_label = f"top{args.topk}" if args.topk is not None else "shared"
    result_type = top_label if "features" in input_types else "curves"
    new_result = REPO / f"results/adaptation/{result_type}/sources_{'-'.join(sources).lower()}"
    globals()["RESULT"] = new_result
    if "features" in input_types and args.manifest is None:
        args.manifest = new_result / "feature_columns.json"
    print(f"[sources] {', '.join(sources)} | [feature_models] {', '.join(feature_models)} | [curve_model] {args.curve_model}")
    print(f"[output] {new_result}")

    validate_inputs(sources, input_types, feature_models, args.curve_model)
    manifest = (load_or_create_manifest(args.manifest.resolve(), sources, args.topk)
                if "features" in input_types else None)
    if not args.dry_run:
        require_cuda()
    stages = ("baseline", "freeze", "finetune", "da") if args.stage == "all" else (args.stage,)
    all_tasks = []
    for stage in stages:
        tasks = build_tasks(
            stage, manifest, sources, args.dry_run, args.ft_epochs, args.da_epochs,
            feature_models, args.curve_model, input_types,
        )
        for input_type in input_types:
            selected = [task for task in tasks if task["input_type"] == input_type]
            write_tasks(selected, RESULT / stage / input_type / "tasks.csv")
        print(f"{stage}: {len(tasks)} tasks ({sum(t['input_type'] == 'features' for t in tasks)} features, "
              f"{sum(t['input_type'] == 'curves' for t in tasks)} curves)")
        all_tasks.extend(tasks)
        if args.dry_run:
            continue
        gpus = [value.strip() for value in args.gpus.replace(" ", ",").split(",") if value.strip()]
        if not gpus:
            raise ValueError("No GPUs configured")
        ok = execute_tasks(tasks, gpus, args.tasks_per_gpu)
        for input_type in input_types:
            selected = [task for task in tasks if task["input_type"] == input_type]
            base = RESULT / stage / input_type
            write_tasks(selected, base / "tasks.csv")
            summarize(selected, base / "summary.csv")
        if not ok:
            raise SystemExit(f"{stage} failed; later stages were not started")
    if not args.dry_run:
        summarize(all_tasks, RESULT / "all_summary.csv")


if __name__ == "__main__":
    main()
