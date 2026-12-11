#!/usr/bin/env python3
"""Fine-tune every parameter of a freeze checkpoint on its target dataset."""

import argparse
import csv
import datetime
import json
import os
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import torch
from accelerate import Accelerator, DistributedDataParallelKwargs, load_checkpoint_in_model
from torch import nn, optim
from torch.optim import lr_scheduler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from data_provider.data_factory import data_provider
from predictor.model_factory import build_model
from utils.tools import EarlyStopping, adjust_learning_rate, del_files, set_seed, vali_baseline


def build_parser():
    parser = argparse.ArgumentParser(description="Fine-tune a freeze checkpoint on its target dataset")
    parser.add_argument("--args_path", required=True, help="freeze checkpoint containing args.json and weights")
    parser.add_argument("--checkpoints", default="./checkpoints/", help="fine-tuned checkpoint root")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--train_epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--alpha1", type=float, default=0.15)
    parser.add_argument("--alpha2", type=float, default=0.10)
    parser.add_argument("--model_comment", default="none")
    parser.add_argument("--results_csv", default=None)
    return parser


def load_args(cli):
    checkpoint = Path(cli.args_path).resolve()
    with (checkpoint / "args.json").open(encoding="utf-8") as handle:
        saved = json.load(handle)

    source_dataset = saved.get("dataset", "")
    target_dataset = saved.get("target_dataset")
    target_root = saved.get("target_root_path")
    if not target_dataset or not target_root:
        raise ValueError("freeze args.json must contain target_dataset and target_root_path")

    saved.update({
        "dataset": target_dataset,
        "root_path": target_root,
        "checkpoints": cli.checkpoints,
        "save_path": cli.checkpoints,
        "train_epochs": cli.train_epochs,
        "patience": cli.patience,
        "accumulation_steps": cli.accumulation_steps,
        "alpha1": cli.alpha1,
        "alpha2": cli.alpha2,
        "model_comment": cli.model_comment,
        "is_training": 1,
    })
    if cli.seed is not None:
        saved["seed"] = cli.seed
    if cli.batch_size is not None:
        saved["batch_size"] = cli.batch_size
    if cli.learning_rate is not None:
        saved["learning_rate"] = cli.learning_rate

    defaults = {
        "seed": 2021,
        "batch_size": 32,
        "feature_type": "extracted_features",
        "task_name": "early_prediction",
        "task_type": "early_prediction",
        "weighted_loss": False,
        "weighted_sampling": False,
        "num_workers": 1,
        "loss": "MSE",
        "lradj": "constant",
        "pct_start": 0.2,
        "wd": 0.0,
    }
    for key, value in defaults.items():
        saved.setdefault(key, value)
    if isinstance(saved.get("feature_columns"), str):
        saved["feature_columns"] = [
            value.strip() for value in saved["feature_columns"].split(",") if value.strip()
        ]
    return argparse.Namespace(**saved), checkpoint, source_dataset, target_dataset


def forward_model(model, args, values, mask, return_embedding=False):
    if args.feature_type == "extracted_features" and args.model in {"Autoformer", "Transformer"}:
        batch_size, seq_len, _ = values.shape
        pred_len = args.pred_len
        device = values.device
        x_mark_enc = torch.zeros(batch_size, seq_len, 4, device=device)
        x_dec = torch.zeros(batch_size, pred_len, args.dec_in, device=device)
        x_mark_dec = torch.zeros(batch_size, pred_len, 4, device=device)
        return model(
            values,
            x_mark_enc,
            x_dec,
            x_mark_dec,
            return_embedding=return_embedding,
        )
    return model(values, mask, return_embedding=return_embedding)


def supervised_loss(args, criterion, outputs, labels, weights, label_scaler):
    outputs = outputs.squeeze(-1) if outputs.ndim == 2 and outputs.shape[-1] == 1 else outputs
    labels = labels.squeeze(-1) if labels.ndim == 2 and labels.shape[-1] == 1 else labels
    weights = weights.to(outputs.device)
    if weights.ndim > 1:
        weights = weights.squeeze()

    if args.loss == "MAPE":
        std = float(np.sqrt(label_scaler.var_[-1]))
        mean = float(label_scaler.mean_[-1])
        predictions = outputs * std + mean
        references = labels * std + mean
        relative = predictions / references.abs().clamp_min(1e-8)
        loss = criterion(relative, torch.ones_like(relative))
    else:
        loss = criterion(outputs, labels)
    return torch.mean(loss * weights)


def append_result(path, row):
    if not path:
        return
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=row)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def main():
    cli = build_parser().parse_args()
    args, freeze_path, source_dataset, target_dataset = load_args(cli)
    set_seed(args.seed)

    accelerator = Accelerator(
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        gradient_accumulation_steps=args.accumulation_steps,
    )
    accelerator.print(
        f"[finetune_feature] model={args.model} source={source_dataset} "
        f"target={target_dataset} feature_type={args.feature_type}"
    )

    accelerator.print("Loading target train/validation/test data...")
    train_data, train_loader = data_provider(args, "train", tokenizer=None)
    label_scaler = train_data.return_label_scaler()
    life_class_scaler = train_data.return_life_class_scaler()
    feature_scaler = (
        train_data.return_feature_scaler() if hasattr(train_data, "return_feature_scaler") else None
    )
    shared = {
        "tokenizer": None,
        "label_scaler": label_scaler,
        "life_class_scaler": life_class_scaler,
    }
    if feature_scaler is not None:
        shared["feature_scaler"] = feature_scaler
    vali_data, vali_loader = data_provider(args, "val", **shared)
    test_data, test_loader = data_provider(args, "test", **shared)
    if not train_loader:
        raise ValueError("target training loader is empty")

    model = build_model(args.model, args)
    load_checkpoint_in_model(model, str(freeze_path))
    accelerator.print(f"Loaded freeze checkpoint: {freeze_path}")

    setting = (
        f"{args.model}_sl{args.seq_len}_lr{args.learning_rate}_dm{args.d_model}"
        f"_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_df{args.d_ff}"
        f"_lradj{args.lradj}_dataset{target_dataset}_loss{args.loss}"
        f"_wd{args.wd}_wl{args.weighted_loss}-{args.model_comment}"
    )
    output_path = Path(args.checkpoints) / setting
    if accelerator.is_local_main_process and output_path.exists():
        del_files(str(output_path))
    output_path.mkdir(parents=True, exist_ok=True)
    accelerator.wait_for_everyone()
    joblib.dump(label_scaler, output_path / "label_scaler")
    joblib.dump(life_class_scaler, output_path / "life_class_scaler")
    if feature_scaler is not None:
        joblib.dump(feature_scaler, output_path / "feature_scaler")
    with (output_path / "args.json").open("w", encoding="utf-8") as handle:
        json.dump(vars(args), handle, indent=2)

    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = optim.Adam(parameters, lr=args.learning_rate, weight_decay=args.wd)
    train_steps = len(train_loader)
    if args.lradj == "COS":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=20, eta_min=1e-8
        )
    else:
        scheduler = lr_scheduler.OneCycleLR(
            optimizer,
            steps_per_epoch=train_steps,
            pct_start=args.pct_start,
            epochs=args.train_epochs,
            max_lr=args.learning_rate,
        )

    criterion = nn.MSELoss(reduction="none")
    early_stopping = EarlyStopping(accelerator=accelerator, patience=args.patience)
    train_loader, vali_loader, test_loader, model, optimizer, scheduler = accelerator.prepare(
        train_loader, vali_loader, test_loader, model, optimizer, scheduler
    )

    best_validation = float("inf")
    best = None
    for epoch in range(args.train_epochs):
        model.train()
        epoch_started = time.time()
        total_loss = 0.0
        for values, mask, labels, _, _, weights, _ in train_loader:
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                values = values.float().to(accelerator.device)
                mask = mask.float().to(accelerator.device)
                labels = labels.float().to(accelerator.device)
                outputs = forward_model(model, args, values, mask)
                loss = supervised_loss(args, criterion, outputs, labels, weights, label_scaler)
                accelerator.backward(loss)
                optimizer.step()
                total_loss += float(loss.detach())
                if args.lradj == "TST":
                    adjust_learning_rate(
                        accelerator, optimizer, scheduler, epoch + 1, args, printout=False
                    )
                    scheduler.step()

        validation = vali_baseline(
            args, accelerator, model, vali_data, vali_loader, criterion, compute_seen_unseen=False
        )
        test = vali_baseline(
            args, accelerator, model, test_data, test_loader, criterion, compute_seen_unseen=True
        )
        validation_rmse, validation_mae, validation_mape, validation_acc15, validation_acc10 = validation
        (
            test_rmse,
            test_mae,
            test_mape,
            test_acc15,
            test_acc10,
            test_unseen_mape,
            test_seen_mape,
            test_unseen_acc15,
            test_seen_acc15,
            test_unseen_acc10,
            test_seen_acc10,
        ) = test
        if validation_mape < best_validation:
            best_validation = validation_mape
            best = {
                "val_MAE": validation_mae,
                "val_RMSE": validation_rmse,
                "val_MAPE": validation_mape,
                "val_acc_15pct": validation_acc15,
                "val_acc_10pct": validation_acc10,
                "test_MAE": test_mae,
                "test_RMSE": test_rmse,
                "test_MAPE": test_mape,
                "test_acc_15pct": test_acc15,
                "test_acc_10pct": test_acc10,
                "test_seen_MAPE": test_seen_mape,
                "test_unseen_MAPE": test_unseen_mape,
                "test_seen_acc_15pct": test_seen_acc15,
                "test_unseen_acc_15pct": test_unseen_acc15,
                "test_seen_acc_10pct": test_seen_acc10,
                "test_unseen_acc_10pct": test_unseen_acc10,
            }

        accelerator.print(
            f"Epoch {epoch + 1} | Train Loss: {total_loss / train_steps:.5f} | "
            f"Val MAPE: {validation_mape:.4f} | Test MAPE: {test_mape:.4f} | "
            f"{time.time() - epoch_started:.1f}s"
        )
        early_stopping(
            epoch + 1, validation_mape, validation_mae, test_mae, model, str(output_path)
        )
        if early_stopping.early_stop:
            accelerator.print("Early stopping triggered")
            accelerator.set_trigger()
        if accelerator.check_trigger():
            break
        if args.lradj != "TST":
            if args.lradj == "COS":
                scheduler.step()
            else:
                adjust_learning_rate(
                    accelerator, optimizer, scheduler, epoch + 1, args, printout=True
                )

    if best is None:
        raise RuntimeError("fine-tuning completed without evaluation metrics")
    accelerator.print(
        f"[Best] Test MAPE: {best['test_MAPE']:.4f} | "
        f"Test RMSE: {best['test_RMSE']:.4f} | Test Acc15: {best['test_acc_15pct']:.4f}"
    )
    if accelerator.is_local_main_process:
        row = {
            "model": args.model,
            "source_dataset": source_dataset,
            "target_dataset": target_dataset,
            "feature_type": args.feature_type,
            "root_path": args.root_path,
            "target_root_path": args.target_root_path,
            "seed": args.seed,
            "model_comment": args.model_comment,
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            **{key: round(float(value), 6) for key, value in best.items()},
            "checkpoint_path": str(output_path),
        }
        append_result(cli.results_csv, row)
        if cli.results_csv:
            accelerator.print(f"Results saved to {cli.results_csv}")


if __name__ == "__main__":
    main()
