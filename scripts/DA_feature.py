#!/usr/bin/env python3
"""Train a predictor with source supervision and source-target MMD alignment."""

import argparse
import csv
import datetime
import json
import os
import sys
import time
from copy import copy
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
from utils.losses import MMD_loss
from utils.tools import EarlyStopping, adjust_learning_rate, del_files, set_seed, vali_baseline


def build_parser():
    parser = argparse.ArgumentParser(description="Domain adaptation with supervised and MMD losses")
    parser.add_argument("--args_path", default=None, help="optional freeze checkpoint")
    parser.add_argument("--model", default=None)
    parser.add_argument("--dataset", default=None, help="source dataset")
    parser.add_argument("--target_dataset", default=None)
    parser.add_argument("--root_path", default=None, help="source data root")
    parser.add_argument("--target_root_path", default=None)
    parser.add_argument("--checkpoints", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--enc_in", type=int, default=38)
    parser.add_argument("--dec_in", type=int, default=1)
    parser.add_argument("--c_out", type=int, default=1)
    parser.add_argument("--d_model", type=int, default=128)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--e_layers", type=int, default=3)
    parser.add_argument("--d_layers", type=int, default=2)
    parser.add_argument("--d_ff", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seq_len", type=int, default=1)
    parser.add_argument("--pred_len", type=int, default=5000)
    parser.add_argument("--early_cycle_threshold", type=int, default=100)
    parser.add_argument("--charge_discharge_length", type=int, default=300)
    parser.add_argument("--patch_len", type=int, default=16)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--train_epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=0.001)
    parser.add_argument("--loss", default="MSE")
    parser.add_argument("--lradj", default="constant")
    parser.add_argument("--pct_start", type=float, default=0.2)
    parser.add_argument("--DA_weight", type=float, default=None)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--wd", type=float, default=0.0)
    parser.add_argument("--weighted_loss", action="store_true")
    parser.add_argument("--weighted_sampling", action="store_true")
    parser.add_argument("--num_workers", type=int, default=1)
    parser.add_argument("--feature_type", default="extracted_features")
    parser.add_argument("--data", default="Dataset_original")
    parser.add_argument("--n_selected", type=int, default=-1)
    parser.add_argument("--feature_columns", default=None)
    parser.add_argument("--label_dir", default=None)
    parser.add_argument("--alpha1", type=float, default=0.15)
    parser.add_argument("--alpha2", type=float, default=0.10)
    parser.add_argument("--task_name", default="early_prediction")
    parser.add_argument("--task_type", default="early_prediction")
    parser.add_argument("--is_training", type=int, default=1)
    parser.add_argument("--model_comment", default="none")
    parser.add_argument("--results_csv", default=None)
    return parser


def load_args(cli):
    checkpoint = Path(cli.args_path).resolve() if cli.args_path else None
    if checkpoint:
        with (checkpoint / "args.json").open(encoding="utf-8") as handle:
            values = json.load(handle)
        override_names = (
            "checkpoints",
            "seed",
            "train_epochs",
            "patience",
            "batch_size",
            "DA_weight",
            "model_comment",
        )
        for name in override_names:
            value = getattr(cli, name)
            if value is not None:
                values[name] = value
    else:
        values = vars(cli).copy()

    defaults = {
        "checkpoints": "./checkpoints/",
        "seed": 2021,
        "train_epochs": 100,
        "patience": 5,
        "batch_size": 32,
        "DA_weight": 1.0,
        "feature_type": "extracted_features",
        "data": "Dataset_original",
        "n_selected": -1,
        "weighted_loss": False,
        "weighted_sampling": False,
        "num_workers": 1,
        "loss": "MSE",
        "lradj": "constant",
        "pct_start": 0.2,
        "wd": 0.0,
        "accumulation_steps": 1,
        "alpha1": 0.15,
        "alpha2": 0.10,
        "task_name": "early_prediction",
        "task_type": "early_prediction",
    }
    for key, value in defaults.items():
        if values.get(key) is None:
            values[key] = value
    required = ("model", "dataset", "target_dataset", "root_path", "target_root_path")
    missing = [name for name in required if not values.get(name)]
    if missing:
        raise ValueError(f"Missing domain-adaptation arguments: {', '.join(missing)}")
    if isinstance(values.get("feature_columns"), str):
        values["feature_columns"] = [
            value.strip() for value in values["feature_columns"].split(",") if value.strip()
        ]
    return argparse.Namespace(**values), checkpoint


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
    args, freeze_path = load_args(cli)
    set_seed(args.seed)
    accelerator = Accelerator(
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
        gradient_accumulation_steps=args.accumulation_steps,
    )
    accelerator.print(
        f"[DA_feature] model={args.model} source={args.dataset} target={args.target_dataset}"
    )

    accelerator.print("Loading source and target training data...")
    train_data, train_loader, target_train_data, target_train_loader = data_provider(
        args,
        "train",
        use_da=True,
        tokenizer=None,
    )
    label_scaler = train_data.return_label_scaler()
    life_class_scaler = train_data.return_life_class_scaler()
    feature_scaler = (
        train_data.return_feature_scaler() if hasattr(train_data, "return_feature_scaler") else None
    )
    eval_args = copy(args)
    eval_args.dataset = args.target_dataset
    eval_args.root_path = args.target_root_path
    shared = {
        "tokenizer": None,
        "label_scaler": label_scaler,
        "life_class_scaler": life_class_scaler,
    }
    if feature_scaler is not None:
        shared["feature_scaler"] = feature_scaler
    vali_data, vali_loader = data_provider(eval_args, "val", **shared)
    test_data, test_loader = data_provider(eval_args, "test", **shared)
    if not train_loader or not target_train_loader:
        raise ValueError("source or target training loader is empty")

    model = build_model(args.model, args)
    if freeze_path:
        load_checkpoint_in_model(model, str(freeze_path))
        accelerator.print(f"Loaded freeze checkpoint: {freeze_path}")

    setting = (
        f"{args.model}_sl{args.seq_len}_lr{args.learning_rate}_dm{args.d_model}"
        f"_nh{args.n_heads}_el{args.e_layers}_dl{args.d_layers}_df{args.d_ff}"
        f"_lradj{args.lradj}_dataset{args.dataset}_loss{args.loss}_wd{args.wd}"
        f"_DAw{args.DA_weight}_bs{args.batch_size}-{args.model_comment}"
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
    accelerator.print(f"Trainable parameters: {sum(p.numel() for p in parameters):,}")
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
    mmd = MMD_loss()
    early_stopping = EarlyStopping(accelerator=accelerator, patience=args.patience)
    (
        train_loader,
        target_train_loader,
        vali_loader,
        test_loader,
        model,
        optimizer,
        scheduler,
    ) = accelerator.prepare(
        train_loader,
        target_train_loader,
        vali_loader,
        test_loader,
        model,
        optimizer,
        scheduler,
    )

    best_validation = float("inf")
    best = None
    for epoch in range(args.train_epochs):
        model.train()
        epoch_started = time.time()
        total_loss = 0.0
        total_source = 0.0
        total_mmd = 0.0
        target_iterator = iter(target_train_loader)
        for values, mask, labels, _, _, weights, _ in train_loader:
            try:
                target_batch = next(target_iterator)
            except StopIteration:
                target_iterator = iter(target_train_loader)
                target_batch = next(target_iterator)
            target_values, target_mask = target_batch[:2]
            with accelerator.accumulate(model):
                optimizer.zero_grad()
                values = values.float().to(accelerator.device)
                mask = mask.float().to(accelerator.device)
                labels = labels.float().to(accelerator.device)
                target_values = target_values.float().to(accelerator.device)
                target_mask = target_mask.float().to(accelerator.device)
                outputs, source_embedding = forward_model(
                    model, args, values, mask, return_embedding=True
                )
                _, target_embedding = forward_model(
                    model, args, target_values, target_mask, return_embedding=True
                )
                source_loss = supervised_loss(
                    args, criterion, outputs, labels, weights, label_scaler
                )
                alignment_loss = mmd(
                    source_embedding.reshape(source_embedding.shape[0], -1),
                    target_embedding.reshape(target_embedding.shape[0], -1),
                )
                loss = source_loss + args.DA_weight * alignment_loss
                accelerator.backward(loss)
                optimizer.step()
                total_loss += float(loss.detach())
                total_source += float(source_loss.detach())
                total_mmd += float(alignment_loss.detach())
                if args.lradj == "TST":
                    adjust_learning_rate(
                        accelerator, optimizer, scheduler, epoch + 1, args, printout=False
                    )
                    scheduler.step()

        validation = vali_baseline(
            eval_args,
            accelerator,
            model,
            vali_data,
            vali_loader,
            criterion,
            compute_seen_unseen=False,
        )
        test = vali_baseline(
            eval_args,
            accelerator,
            model,
            test_data,
            test_loader,
            criterion,
            compute_seen_unseen=True,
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
            f"Epoch {epoch + 1} | Loss: {total_loss / train_steps:.5f} | "
            f"Source: {total_source / train_steps:.5f} | MMD: {total_mmd / train_steps:.5f} | "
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
        raise RuntimeError("domain adaptation completed without evaluation metrics")
    accelerator.print(
        f"[Best] Test MAPE: {best['test_MAPE']:.4f} | "
        f"Test RMSE: {best['test_RMSE']:.4f} | Test Acc15: {best['test_acc_15pct']:.4f}"
    )
    if accelerator.is_local_main_process:
        row = {
            "model": args.model,
            "source_dataset": args.dataset,
            "target_dataset": args.target_dataset,
            "feature_type": args.feature_type,
            "root_path": args.root_path,
            "target_root_path": args.target_root_path,
            "seed": args.seed,
            "DA_weight": args.DA_weight,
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
