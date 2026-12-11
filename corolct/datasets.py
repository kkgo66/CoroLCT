from __future__ import annotations

import random
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from torch.utils.data import Dataset

from .data_utils import annotations_to_tensor, read_jsonl, resolve_path
from .transforms import load_image


class SingleViewDataset(Dataset):
    """Independent angiograms used in Stage 1 detector training."""

    def __init__(self, manifest: str | Path, data_root: str | Path, image_size: int = 512) -> None:
        self.items = read_jsonl(manifest)
        self.data_root = Path(data_root)
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        path = resolve_path(item["image"], self.data_root)
        _, image = load_image(path, image_size=self.image_size)
        return {
            "sample_id": str(item.get("sample_id", f"image_{index:06d}")),
            "image": image,
            "image_path": path,
            "annotations": annotations_to_tensor(item.get("annotations", [])),
        }


def collate_single_view(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "sample_id": [item["sample_id"] for item in batch],
        "image": torch.stack([item["image"] for item in batch]),
        "image_path": [item["image_path"] for item in batch],
        "annotations": [item["annotations"] for item in batch],
    }


class AssociationPairDataset(Dataset):
    """Synthetic image pairs with normalized bidirectional point correspondences."""

    def __init__(self, manifest: str | Path, data_root: str | Path, image_size: int = 512) -> None:
        self.items = read_jsonl(manifest)
        self.data_root = Path(data_root)
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        path_a = resolve_path(item["image_a"], self.data_root)
        path_b = resolve_path(item["image_b"], self.data_root)
        _, image_a = load_image(path_a, image_size=self.image_size)
        _, image_b = load_image(path_b, image_size=self.image_size)
        points_a = torch.as_tensor(item.get("points_a", []), dtype=torch.float32).reshape(-1, 2)
        points_b = torch.as_tensor(item.get("points_b", []), dtype=torch.float32).reshape(-1, 2)
        count = min(points_a.shape[0], points_b.shape[0])
        weights = torch.as_tensor(item.get("weights", [1.0] * count), dtype=torch.float32)[:count]
        return {
            "pair_id": str(item.get("pair_id", f"pair_{index:06d}")),
            "seed_id": str(item.get("seed_id", "")),
            "images": torch.stack([image_a, image_b]),
            "image_paths": [path_a, path_b],
            "points_a": points_a[:count].clamp(0.0, 1.0),
            "points_b": points_b[:count].clamp(0.0, 1.0),
            "weights": weights,
        }


def collate_association_pairs(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    records: List[Dict[str, Any]] = []
    for batch_index, item in enumerate(batch):
        records.append(
            {
                "batch_index": batch_index,
                "view_a": 0,
                "view_b": 1,
                "points_a": item["points_a"],
                "points_b": item["points_b"],
                "weights": item["weights"],
            }
        )
    return {
        "pair_id": [item["pair_id"] for item in batch],
        "seed_id": [item["seed_id"] for item in batch],
        "images": torch.stack([item["images"] for item in batch]),
        "view_mask": torch.ones((len(batch), 2), dtype=torch.bool),
        "keypoint_records": records,
        "image_paths": [item["image_paths"] for item in batch],
    }


class CaseDataset(Dataset):
    """Patient-level groups with a variable number of views for Stage 3."""

    def __init__(
        self,
        manifest: str | Path,
        data_root: str | Path,
        image_size: int = 512,
        max_views: int = 0,
        random_views: bool = False,
    ) -> None:
        self.items = read_jsonl(manifest)
        self.data_root = Path(data_root)
        self.image_size = int(image_size)
        self.max_views = int(max_views)
        self.random_views = bool(random_views)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        item = self.items[index]
        views: Sequence[Dict[str, Any]] = item.get("views", [])
        if not views:
            raise ValueError(f"Case {item.get('case_id', index)} has no views")
        selected = list(range(len(views)))
        if self.max_views > 0 and len(selected) > self.max_views:
            selected = sorted(random.sample(selected, self.max_views)) if self.random_views else selected[: self.max_views]

        images: List[torch.Tensor] = []
        paths: List[str] = []
        annotations: List[torch.Tensor] = []
        view_ids: List[str] = []
        for view_index in selected:
            view = views[view_index]
            path = resolve_path(view["image"], self.data_root)
            _, image = load_image(path, image_size=self.image_size)
            images.append(image)
            paths.append(path)
            annotations.append(annotations_to_tensor(view.get("annotations", [])))
            view_ids.append(str(view.get("view_id", f"view_{view_index:02d}")))

        return {
            "case_id": str(item.get("case_id", f"case_{index:06d}")),
            "territory": str(item.get("territory", "")),
            "images": torch.stack(images),
            "image_paths": paths,
            "view_ids": view_ids,
            "annotations": annotations,
        }


def collate_cases(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    batch_size = len(batch)
    max_views = max(item["images"].shape[0] for item in batch)
    channels, height, width = batch[0]["images"].shape[1:]
    images = batch[0]["images"].new_zeros((batch_size, max_views, channels, height, width))
    view_mask = torch.zeros((batch_size, max_views), dtype=torch.bool)
    annotations: List[List[torch.Tensor]] = []

    for batch_index, item in enumerate(batch):
        count = item["images"].shape[0]
        images[batch_index, :count] = item["images"]
        view_mask[batch_index, :count] = True
        padding = [torch.zeros((0, 7), dtype=torch.float32) for _ in range(max_views - count)]
        annotations.append(item["annotations"] + padding)

    return {
        "case_id": [item["case_id"] for item in batch],
        "territory": [item["territory"] for item in batch],
        "images": images,
        "view_mask": view_mask,
        "annotations": annotations,
        "image_paths": [item["image_paths"] for item in batch],
        "view_ids": [item["view_ids"] for item in batch],
    }


def move_batch_to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    for key in ("image", "images", "view_mask"):
        if key in batch:
            batch[key] = batch[key].to(device, non_blocking=True)
    if "annotations" in batch:
        if batch["annotations"] and isinstance(batch["annotations"][0], list):
            batch["annotations"] = [
                [annotation.to(device, non_blocking=True) for annotation in case]
                for case in batch["annotations"]
            ]
        else:
            batch["annotations"] = [annotation.to(device, non_blocking=True) for annotation in batch["annotations"]]
    return batch


def flatten_case_annotations(annotations: List[List[torch.Tensor]]) -> List[torch.Tensor]:
    return [annotation for case in annotations for annotation in case]