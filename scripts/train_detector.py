from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corolct.checkpoint import save_checkpoint
from corolct.data_utils import load_yaml, make_yolo_batch, seed_everything, tensor_to_annotations, trainable_parameters, write_json
from corolct.datasets import SingleViewDataset, collate_single_view, move_batch_to_device
from corolct.metrics import detection_metrics
from corolct.model import CoroLCT
from corolct.training import append_history, assert_dataset_size, cosine_scheduler, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 1: train the shared single-view OBB detector.")
    parser.add_argument("--config", default="configs/detector.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


@torch.no_grad()
def validate(
    model: CoroLCT,
    loader: DataLoader,
    device: torch.device,
    config: Dict[str, Any],
) -> Dict[str, float]:
    model.eval()
    predictions: List[List[Dict[str, float]]] = []
    targets: List[List[Dict[str, float]]] = []
    losses: List[float] = []
    evaluation = config["evaluation"]
    image_size = int(config["data"]["image_size"])
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        output = model.forward_single_view(batch["image"])
        yolo_batch = make_yolo_batch(batch["image"], batch["annotations"])
        losses.append(float(model.detector.loss(output, yolo_batch)["total"].cpu()))
        predictions.extend(
            model.detector.decode(
                output,
                image_size=image_size,
                confidence_threshold=float(evaluation["ap_confidence_threshold"]),
                nms_iou_threshold=float(evaluation["nms_iou_threshold"]),
            )
        )
        targets.extend(tensor_to_annotations(item) for item in batch["annotations"])
    metrics = detection_metrics(
        predictions,
        targets,
        confidence_threshold=float(evaluation["confidence_threshold"]),
        iou_threshold=float(evaluation["iou_threshold"]),
    )
    metrics["loss"] = float(np.mean(losses)) if losses else 0.0
    return metrics


def main() -> None:
    args = parse_args()
    config = load_yaml(ROOT / args.config)
    training = config["training"]
    data = config["data"]
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = resolve_device(str(training["device"] if args.device is None else args.device))
    seed_everything(seed)

    train_dataset = SingleViewDataset(
        ROOT / data["train_manifest"],
        ROOT / data["root"],
        image_size=int(data["image_size"]),
    )
    val_dataset = SingleViewDataset(
        ROOT / data["val_manifest"],
        ROOT / data["root"],
        image_size=int(data["image_size"]),
    )
    assert_dataset_size("Stage 1 training set", len(train_dataset), data.get("expected_train_images"))
    loader_kwargs = {
        "num_workers": int(training["workers"]),
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_single_view,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        **loader_kwargs,
    )

    model = CoroLCT(**config["model"]).to(device)
    model.set_training_stage("detector")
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
    best_map50 = -1.0

    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        train_losses: List[float] = []
        for batch in train_loader:
            batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            output = model.forward_single_view(batch["image"])
            loss = model.detector.loss(
                output,
                make_yolo_batch(batch["image"], batch["annotations"]),
            )["total"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, float(training["gradient_clip"]))
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))
        scheduler.step()
        validation = validate(model, val_loader, device, config)
        record = {
            "epoch": epoch,
            "seed": seed,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(np.mean(train_losses)) if train_losses else 0.0,
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_checkpoint(run_dir / "last.pt", model, epoch, "detector", validation, config)
        if validation["map50"] > best_map50:
            best_map50 = validation["map50"]
            save_checkpoint(run_dir / "best.pt", model, epoch, "detector", validation, config)
        append_history(run_dir / "history.json", history)

    write_json(
        run_dir / "summary.json",
        {
            "stage": "detector",
            "selection_metric": "validation mAP50",
            "best_map50": best_map50,
            "train_images": len(train_dataset),
            "validation_images": len(val_dataset),
            "seed": seed,
        },
    )


if __name__ == "__main__":
    main()