#!/usr/bin/env python3
"""Generate TrackFS ablations, No-FS decomposition, and Lasso baseline predictions.

Matches Table 4 (main paper) and Table B6 (Appendix B.3):
- Rank-1 backbones & subset sizes:
  Li-ion -> GRU (K=20), Na-ion -> iTransformer (K=20),
  Zn-ion -> MLP (K=15), CALB -> LSTM (K=15).
- Variants: trackfs, no_pearson, no_mi, no_priority, no_target_gate,
  no_residual_gate, corr, mi, lasso, no_fe (No FS, all extracted features).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PYTHON = os.environ.get("PYTHON_BIN", sys.executable)
VARIANTS = (
    "trackfs", "no_pearson", "no_mi", "no_priority", "no_target_gate",
    "no_residual_gate", "corr", "mi", "lasso", "no_fe",
)
LIION = ("CALCE", "HNEI", "HUST", "ISU_ILCC", "MATR", "MICH",
         "MICH_EXP", "RWTH", "SNL", "Stanford", "Tongji", "XJTU")
FAMILIES = {
    "liion": {
        "model": "GRU",
        "n_selected": 20,
        "config_fallback": None,
        "datasets": [
            ("ISU-ILCC" if name == "ISU_ILCC" else name, name, name, name, "2021")
            for name in LIION
        ],
    },
    "calb": {
        "model": "LSTM",
        "n_selected": 15,
        "config_fallback": "CALB2024",
        "datasets": [
            ("CALB", "CALB", "2021", "CALB", "2021"),
            ("CALB", "CALB_42", "42", "CALB42", "42"),
            ("CALB", "CALB_2024", "2024", "CALB2024", "2024"),
        ],
    },
    "naion": {
        "model": "iTransformer",
        "n_selected": 20,
        "config_fallback": "NAion2024",
        "datasets": [
            ("Na", "NAion_2021", "2021", "NAion", "2021"),
            ("Na", "NAion_42", "42", "NAion42", "42"),
            ("Na", "NAion_2024", "2024", "NAion2024", "2024"),
        ],
    },
    "znion": {
        "model": "MLP",
        "n_selected": 15,
        "config_fallback": "ZN-coin2024",
        "datasets": [
            ("ZN-coin", "ZN-coin", "2021", "ZN-coin", "2021"),
            ("ZN-coin", "ZN_42", "42", "ZN-coin42", "42"),
            ("ZN-coin", "ZN_2024", "2024", "ZN-coin2024", "2024"),
        ],
    },
}


def resolve_config_dataset(model: str, dataset: str, fallback: str | None) -> str:
    config_path = REPO / "configs" / f"{model}_best_hparams.json"
    data = json.loads(config_path.read_text(encoding="utf-8"))
    if dataset in data:
        return dataset
    if fallback and fallback in data:
        return fallback
    raise ValueError(f"{config_path} has no entry for {dataset!r} or fallback {fallback!r}")


def run(command, dry_run, log_path=None):
    print(shlex.join(str(part) for part in command))
    if dry_run:
        return
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("w", encoding="utf-8") as stream:
            subprocess.run(command, cwd=REPO, check=True, stdout=stream, stderr=subprocess.STDOUT)
    else:
        subprocess.run(command, cwd=REPO, check=True)


def is_skipped(variant, family):
    return (variant == "no_residual_gate" and family in {"liion", "znion"}) or (
        variant == "no_target_gate" and family in {"naion", "calb"}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--prediction-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.selection_only and args.prediction_only:
        parser.error("--selection-only and --prediction-only are mutually exclusive")
    variants = tuple(item.strip() for item in args.variants.split(",") if item.strip())
    unknown = sorted(set(variants) - set(VARIANTS))
    if unknown:
        parser.error(f"unknown variants: {', '.join(unknown)}")

    for variant in variants:
        for family, spec in FAMILIES.items():
            if is_skipped(variant, family):
                continue
            n_selected = "-1" if variant == "no_fe" else str(spec["n_selected"])
            for source_id, split_id, output_leaf, run_dataset, seed in spec["datasets"]:
                root = REPO / "datasets" / "ablation" / variant / family / output_leaf
                report = REPO / "results" / "feature_reports" / "ablation" / variant / family
                if not args.prediction_only:
                    command = [
                        PYTHON, "run_feature_selection.py",
                        "--dataset_id", source_id,
                        "--split_dataset_id", split_id,
                        "--output_dataset_id", output_leaf,
                        "--selector_method", variant,
                        "--top_k", str(spec["n_selected"]),
                        "--output_dir", str(root.parent),
                        "--report_dir", str(report),
                    ]
                    run(command, args.dry_run)
                if args.selection_only:
                    continue
                cfg_dataset = resolve_config_dataset(spec["model"], run_dataset, spec["config_fallback"])
                for repeat in range(1, args.repeats + 1):
                    task_id = f"{variant}_{family}_{run_dataset}_r{repeat}"
                    results = REPO / "results" / "ablation" / variant
                    command = [
                        PYTHON, "run_main.py",
                        "--model", spec["model"],
                        "--dataset", run_dataset,
                        "--config_dataset", cfg_dataset,
                        "--config", str(REPO / "configs" / f"{spec['model']}_best_hparams.json"),
                        "--data", "Dataset_original",
                        "--task_type", "early_prediction",
                        "--feature_type", "extracted_features",
                        "--root_path", str(root),
                        "--n_selected", n_selected,
                        "--seq_len", "1",
                        "--pred_len", "5000",
                        "--early_cycle_threshold", "100",
                        "--charge_discharge_length", "300",
                        "--train_epochs", "100",
                        "--patience", "5",
                        "--seed", seed,
                        "--is_training", "1",
                        "--batch_type", task_id,
                        "--model_comment", task_id,
                        "--results_root", str(results),
                        "--checkpoints", str(results / "checkpoints" / task_id),
                    ]
                    run(command, args.dry_run, results / "logs" / f"{task_id}.log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
