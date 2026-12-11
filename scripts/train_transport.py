from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corolct.checkpoint import load_model, save_checkpoint
from corolct.data_utils import load_yaml, make_yolo_batch, seed_everything, tensor_to_annotations, trainable_parameters, write_json
from corolct.datasets import CaseDataset, collate_cases, flatten_case_annotations, move_batch_to_device
from corolct.metrics import detection_metrics
from corolct.training import append_history, assert_dataset_size, cosine_scheduler, resolve_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3: train lesion-conditioned transport on case-level views.")
    parser.add_argument("--config", default="configs/transport.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--association-checkpoint", default=None)
    return parser.parse_args()


def select_valid(
    decoded: List[List[Dict[str, float]]],
    batch: Dict[str, Any],
) -> Tuple[List[List[Dict[str, float]]], List[List[Dict[str, float]]]]:
    predictions: List[List[Dict[str, float]]] = []
    targets: List[List[Dict[str, float]]] = []
    flat_index = 0
    for case_index, case_annotations in enumerate(batch["annotations"]):
        for view_index, annotations in enumerate(case_annotations):
            if bool(batch["view_mask"][case_index, view_index].item()):
                predictions.append(decoded[flat_index])
                targets.append(tensor_to_annotations(annotations))
            flat_index += 1
    return predictions, targets


def train_epoch(
    model,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    gradient_clip: float,
) -> float:
    model.train()
    model.detector.eval()
    parameters = trainable_parameters(model)
    losses: List[float] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        optimizer.zero_grad(set_to_none=True)
        result = model.forward_multiview(
            batch["images"],
            batch["view_mask"],
            force_transport=True,
        )
        flat_images = batch["images"].flatten(0, 1)
        yolo_batch = make_yolo_batch(
            flat_images,
            flatten_case_annotations(batch["annotations"]),
        )
        loss = model.detector.loss(result["output"], yolo_batch)["total"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, gradient_clip)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def validate(
    model,
    loader: DataLoader,
    device: torch.device,
    config: Dict[str, Any],
) -> Dict[str, float]:
    model.eval()
    fused_predictions: List[List[Dict[str, float]]] = []
    base_predictions: List[List[Dict[str, float]]] = []
    targets: List[List[Dict[str, float]]] = []
    losses: List[float] = []
    evaluation = config["evaluation"]
    image_size = int(config["data"]["image_size"])
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        result = model.forward_multiview(
            batch["images"],
            batch["view_mask"],
            force_transport=True,
        )
        flat_images = batch["images"].flatten(0, 1)
        yolo_batch = make_yolo_batch(
            flat_images,
            flatten_case_annotations(batch["annotations"]),
        )
        losses.append(float(model.detector.loss(result["output"], yolo_batch)["total"].cpu()))
        fused_decoded = model.detector.decode(
            result["output"],
            image_size=image_size,
            confidence_threshold=float(evaluation["ap_confidence_threshold"]),
            nms_iou_threshold=float(evaluation["nms_iou_threshold"]),
        )
        base_decoded = model.detector.decode(
            result["base_output"],
            image_size=image_size,
            confidence_threshold=float(evaluation["ap_confidence_threshold"]),
            nms_iou_threshold=float(evaluation["nms_iou_threshold"]),
        )
        fused_valid, target_valid = select_valid(fused_decoded, batch)
        base_valid, _ = select_valid(base_decoded, batch)
        fused_predictions.extend(fused_valid)
        base_predictions.extend(base_valid)
        targets.extend(target_valid)

    metric_kwargs = {
        "confidence_threshold": float(evaluation["confidence_threshold"]),
        "iou_threshold": float(evaluation["iou_threshold"]),
    }
    fused_metrics = detection_metrics(fused_predictions, targets, **metric_kwargs)
    base_metrics = detection_metrics(base_predictions, targets, **metric_kwargs)
    output = {f"corolct_{key}": value for key, value in fused_metrics.items()}
    output.update({f"single_view_{key}": value for key, value in base_metrics.items()})
    output["loss"] = float(np.mean(losses)) if losses else 0.0
    return output


def main() -> None:
    args = parse_args()
    config = load_yaml(ROOT / args.config)
    training = config["training"]
    data = config["data"]
    if int(training["batch_size"]) != 1:
        raise ValueError("The paper configuration uses one case per Stage 3 batch")
    seed = int(training["seed"] if args.seed is None else args.seed)
    device = resolve_device(str(training["device"] if args.device is None else args.device))
    seed_everything(seed)

    train_dataset = CaseDataset(
        ROOT / data["train_manifest"],
        ROOT / data["root"],
        image_size=int(data["image_size"]),
        max_views=int(data["max_train_views"]),
        random_views=True,
    )
    val_dataset = CaseDataset(
        ROOT / data["val_manifest"],
        ROOT / data["root"],
        image_size=int(data["image_size"]),
        max_views=int(data.get("max_val_views", 0)),
        random_views=False,
    )
    assert_dataset_size("Stage 3 training set", len(train_dataset), data.get("expected_train_cases"))
    assert_dataset_size("Stage 3 validation set", len(val_dataset), data.get("expected_val_cases"))
    loader_kwargs = {
        "batch_size": 1,
        "num_workers": int(training["workers"]),
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_cases,
    }
    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)

    checkpoint_path = args.association_checkpoint or config["initial_checkpoint"]
    model, _ = load_model(ROOT / checkpoint_path, device=device, stage="transport")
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
        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            device,
            float(training["gradient_clip"]),
        )
        validation = validate(model, val_loader, device, config)
        scheduler.step()
        record = {
            "epoch": epoch,
            "seed": seed,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_loss": train_loss,
            "validation": validation,
        }
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_checkpoint(run_dir / "last.pt", model, epoch, "transport", validation, config)
        if validation["corolct_map50"] > best_map50:
            best_map50 = validation["corolct_map50"]
            save_checkpoint(run_dir / "best.pt", model, epoch, "transport", validation, config)
        append_history(run_dir / "history.json", history)

    write_json(
        run_dir / "summary.json",
        {
            "stage": "transport",
            "selection_metric": "clinical validation CoroLCT mAP50",
            "best_map50": best_map50,
            "train_cases": len(train_dataset),
            "validation_cases": len(val_dataset),
            "seed": seed,
        },
    )


if __name__ == "__main__":
    main()