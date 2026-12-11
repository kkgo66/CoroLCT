from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping

import numpy as np
import torch
import yaml


def read_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from error
    return rows


def write_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")


def load_yaml(path: str | Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"Configuration must be a mapping: {path}")
    return payload


def resolve_path(path: str | Path, data_root: str | Path | None) -> str:
    candidate = Path(path)
    if candidate.is_absolute() or data_root is None:
        return str(candidate)
    return str(Path(data_root) / candidate)


def annotations_to_tensor(items: Iterable[Mapping[str, Any]]) -> torch.Tensor:
    rows = [
        [
            float(item.get("class_id", 0)),
            float(item.get("cx", 0.0)),
            float(item.get("cy", 0.0)),
            float(item.get("width", 0.0)),
            float(item.get("height", 0.0)),
            float(item.get("angle", 0.0)),
            float(item.get("confidence", 1.0)),
        ]
        for item in items
    ]
    return torch.tensor(rows, dtype=torch.float32) if rows else torch.zeros((0, 7), dtype=torch.float32)


def tensor_to_annotations(tensor: torch.Tensor) -> List[Dict[str, float]]:
    output: List[Dict[str, float]] = []
    for row in tensor.detach().cpu().tolist():
        output.append(
            {
                "class_id": int(row[0]),
                "cx": float(row[1]),
                "cy": float(row[2]),
                "width": float(row[3]),
                "height": float(row[4]),
                "angle": float(row[5]),
                "confidence": float(row[6]) if len(row) > 6 else 1.0,
            }
        )
    return output


def make_yolo_batch(images: torch.Tensor, annotations: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Convert normalized xywhr annotations to an Ultralytics OBB loss batch."""
    batch_indices: List[float] = []
    classes: List[List[float]] = []
    boxes: List[List[float]] = []
    device = images.device

    for image_index, image_annotations in enumerate(annotations):
        for row in image_annotations.to(device):
            width = float(row[3])
            height = float(row[4])
            if width <= 0.0 or height <= 0.0:
                continue
            batch_indices.append(float(image_index))
            classes.append([float(row[0])])
            boxes.append(
                [
                    float(row[1].clamp(0.0, 1.0)),
                    float(row[2].clamp(0.0, 1.0)),
                    float(row[3].clamp(1e-6, 1.0)),
                    float(row[4].clamp(1e-6, 1.0)),
                    float(row[5]),
                ]
            )

    if boxes:
        batch_index_tensor = torch.tensor(batch_indices, dtype=torch.float32, device=device)
        class_tensor = torch.tensor(classes, dtype=torch.float32, device=device)
        box_tensor = torch.tensor(boxes, dtype=torch.float32, device=device)
    else:
        batch_index_tensor = torch.zeros((0,), dtype=torch.float32, device=device)
        class_tensor = torch.zeros((0, 1), dtype=torch.float32, device=device)
        box_tensor = torch.zeros((0, 5), dtype=torch.float32, device=device)

    return {
        "img": images,
        "batch_idx": batch_index_tensor,
        "cls": class_tensor,
        "bboxes": box_tensor,
    }


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def trainable_parameters(module: torch.nn.Module) -> List[torch.nn.Parameter]:
    return [parameter for parameter in module.parameters() if parameter.requires_grad]