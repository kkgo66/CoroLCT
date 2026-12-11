from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corolct.checkpoint import load_model, save_checkpoint
from corolct.data_utils import load_yaml, seed_everything, trainable_parameters, write_json
from corolct.datasets import AssociationPairDataset, collate_association_pairs
from corolct.training import append_history, assert_dataset_size, cosine_scheduler, mean_rows, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: train cross-view association from synthetic keypoints.")
    parser.add_argument("--config", default="configs/association.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--detector-checkpoint", default=None)
    return parser.parse_args()


def run_epoch(
    model,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    gradient_clip: float,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    model.detector.eval()
    rows: List[Dict[str, float]] = []
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for batch in loader:
            images = batch["images"].to(device, non_blocking=True)
            view_mask = batch["view_mask"].to(device, non_blocking=True)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
            output = model.forward_multiview(
                images,
                view_mask,
                keypoint_records=batch["keypoint_records"],
                force_transport=False,
            )
            metrics = output["association_loss"]
            loss = metrics["loss"]
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_parameters(model), gradient_clip)
                optimizer.step()
            rows.append(
                {
                    "loss": float(loss.detach().cpu()),
                    "accuracy": float(metrics["accuracy"].detach().cpu()),
                    "valid_points": float(metrics["valid_points"].detach().cpu()),
                }
            )
    return mean_rows(rows)


def main() -> None:
    args = parse_args()
    config = load_yaml(ROOT / args.config)
    training = config["training"]
    data = config["data"]
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = resolve_device(str(training["device"] if args.device is None else args.device))
    seed_everything(seed)

    train_dataset = AssociationPairDataset(
        ROOT / data["train_manifest"],
        ROOT / data["root"],
        image_size=int(data["image_size"]),
    )
    val_dataset = AssociationPairDataset(
        ROOT / data["val_manifest"],
        ROOT / data["root"],
        image_size=int(data["image_size"]),
    )
    assert_dataset_size("Stage 2 training set", len(train_dataset), data.get("expected_train_pairs"))
    assert_dataset_size("Stage 2 validation set", len(val_dataset), data.get("expected_val_pairs"))
    loader_kwargs = {
        "batch_size": int(training["batch_size"]),
        "num_workers": int(training["workers"]),
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_association_pairs,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    checkpoint_path = args.detector_checkpoint or config["initial_checkpoint"]
    model, _ = load_model(ROOT / checkpoint_path, device=device, stage="association")
    parameters = trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    scheduler = cosine_scheduler(optimizer, int(training["epochs"]))
    run_dir = ROOT / training["output_dir"] / f"seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    history: List[Dict[str, Any]] = []
    best_validation_loss = float("inf")

    for epoch in range(1, int(training["epochs"]) + 1):
        train_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            float(training["gradient_clip"]),
        )
        val_metrics = run_epoch(
            model,
            val_loader,
            device,
            None,
            float(training["gradient_clip"]),
        )
        scheduler.step()
        record = {
            "epoch": epoch,
            "seed": seed,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train": train_metrics,
            "validation": val_metrics,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_checkpoint(run_dir / "last.pt", model, epoch, "association", val_metrics, config)
        if val_metrics["loss"] < best_validation_loss:
            best_validation_loss = val_metrics["loss"]
            save_checkpoint(run_dir / "best.pt", model, epoch, "association", val_metrics, config)
        append_history(run_dir / "history.json", history)

    write_json(
        run_dir / "summary.json",
        {
            "stage": "association",
            "selection_metric": "minimum seed-disjoint validation association loss",
            "best_validation_loss": best_validation_loss,
            "train_pairs": len(train_dataset),
            "validation_pairs": len(val_dataset),
            "seed": seed,
        },
    )


if __name__ == "__main__":
    main()