from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from ultralytics.utils.metrics import batch_probiou


def annotation_to_xywhr(item: Dict[str, float]) -> List[float]:
    return [
        float(item["cx"]),
        float(item["cy"]),
        float(item["width"]),
        float(item["height"]),
        float(item.get("angle", 0.0)),
    ]


def rotated_iou_matrix(
    predictions: Sequence[Dict[str, float]],
    targets: Sequence[Dict[str, float]],
) -> np.ndarray:
    if not predictions or not targets:
        return np.zeros((len(predictions), len(targets)), dtype=np.float32)
    pred_tensor = torch.tensor([annotation_to_xywhr(item) for item in predictions], dtype=torch.float32)
    target_tensor = torch.tensor([annotation_to_xywhr(item) for item in targets], dtype=torch.float32)
    return batch_probiou(pred_tensor, target_tensor).cpu().numpy()


def greedy_match(
    predictions: Sequence[Dict[str, float]],
    targets: Sequence[Dict[str, float]],
    iou_threshold: float,
) -> Tuple[int, int, int]:
    if not predictions:
        return 0, 0, len(targets)
    if not targets:
        return 0, len(predictions), 0
    order = np.argsort([-float(item.get("confidence", 1.0)) for item in predictions])
    ious = rotated_iou_matrix(predictions, targets)
    used_targets: set[int] = set()
    true_positives = 0
    for prediction_index in order:
        class_id = int(predictions[prediction_index].get("class_id", 0))
        candidates = [
            target_index
            for target_index, target in enumerate(targets)
            if target_index not in used_targets
            and int(target.get("class_id", 0)) == class_id
        ]
        if not candidates:
            continue
        best_target = max(candidates, key=lambda target_index: float(ious[prediction_index, target_index]))
        if float(ious[prediction_index, best_target]) >= float(iou_threshold):
            used_targets.add(best_target)
            true_positives += 1
    false_positives = len(predictions) - true_positives
    false_negatives = len(targets) - true_positives
    return true_positives, false_positives, false_negatives


def interpolated_ap(recall: np.ndarray, precision: np.ndarray) -> float:
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [0.0]))
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    sample_points = np.linspace(0.0, 1.0, 101)
    sampled_precision = np.interp(sample_points, recall, precision)
    return float(np.trapz(sampled_precision, sample_points))


def average_precision_at_iou(
    predictions: Sequence[Sequence[Dict[str, float]]],
    targets: Sequence[Sequence[Dict[str, float]]],
    iou_threshold: float = 0.50,
) -> float:
    class_ids = sorted(
        {
            int(item.get("class_id", 0))
            for image_targets in targets
            for item in image_targets
        }
    )
    if not class_ids:
        return 0.0
    class_aps: List[float] = []
    for class_id in class_ids:
        ground_truth_count = sum(
            int(item.get("class_id", 0) == class_id)
            for image_targets in targets
            for item in image_targets
        )
        ranked: List[Tuple[float, int, int]] = []
        for image_index, image_predictions in enumerate(predictions):
            for prediction_index, prediction in enumerate(image_predictions):
                if int(prediction.get("class_id", 0)) == class_id:
                    ranked.append(
                        (
                            float(prediction.get("confidence", 1.0)),
                            image_index,
                            prediction_index,
                        )
                    )
        ranked.sort(key=lambda row: row[0], reverse=True)
        matched: List[set[int]] = [set() for _ in targets]
        true_positive = np.zeros(len(ranked), dtype=np.float64)
        false_positive = np.zeros(len(ranked), dtype=np.float64)

        iou_cache: Dict[int, np.ndarray] = {}
        for rank, (_, image_index, prediction_index) in enumerate(ranked):
            image_targets = targets[image_index]
            candidates = [
                target_index
                for target_index, target in enumerate(image_targets)
                if int(target.get("class_id", 0)) == class_id
                and target_index not in matched[image_index]
            ]
            if not candidates:
                false_positive[rank] = 1.0
                continue
            if image_index not in iou_cache:
                iou_cache[image_index] = rotated_iou_matrix(predictions[image_index], image_targets)
            ious = iou_cache[image_index]
            best_target = max(
                candidates,
                key=lambda target_index: float(ious[prediction_index, target_index]),
            )
            if float(ious[prediction_index, best_target]) >= float(iou_threshold):
                matched[image_index].add(best_target)
                true_positive[rank] = 1.0
            else:
                false_positive[rank] = 1.0

        if ground_truth_count == 0:
            continue
        cumulative_tp = np.cumsum(true_positive)
        cumulative_fp = np.cumsum(false_positive)
        recall = cumulative_tp / max(ground_truth_count, 1)
        precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
        class_aps.append(interpolated_ap(recall, precision))
    return float(np.mean(class_aps)) if class_aps else 0.0


def detection_metrics(
    predictions: Sequence[Sequence[Dict[str, float]]],
    targets: Sequence[Sequence[Dict[str, float]]],
    confidence_threshold: float = 0.25,
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    if len(predictions) != len(targets):
        raise ValueError("predictions and targets must have equal length")
    true_positive = false_positive = false_negative = 0
    for image_predictions, image_targets in zip(predictions, targets):
        filtered = [
            item
            for item in image_predictions
            if float(item.get("confidence", 1.0)) >= float(confidence_threshold)
        ]
        tp, fp, fn = greedy_match(filtered, image_targets, iou_threshold=iou_threshold)
        true_positive += tp
        false_positive += fp
        false_negative += fn
    precision = true_positive / max(true_positive + false_positive, 1)
    recall = true_positive / max(true_positive + false_negative, 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "map50": average_precision_at_iou(predictions, targets, iou_threshold=iou_threshold),
        "tp": float(true_positive),
        "fp": float(false_positive),
        "fn": float(false_negative),
    }


def correspondence_metrics(
    predicted: torch.Tensor,
    target: torch.Tensor,
    image_size: int | Tuple[int, int],
    thresholds: Iterable[float] = (1.0, 2.0, 4.0),
) -> Dict[str, float]:
    predicted = predicted.detach().cpu().float().reshape(-1, 2)
    target = target.detach().cpu().float().reshape(-1, 2)
    count = min(predicted.shape[0], target.shape[0])
    if count == 0:
        return {"mce": 0.0, **{f"pck@{threshold:g}": 0.0 for threshold in thresholds}}
    if isinstance(image_size, int):
        width = height = float(image_size)
    else:
        height, width = map(float, image_size)
    scale = torch.tensor([width, height])
    errors = torch.linalg.vector_norm((predicted[:count] - target[:count]) * scale, dim=1)
    result = {"mce": float(errors.mean())}
    for threshold in thresholds:
        result[f"pck@{threshold:g}"] = float((errors <= float(threshold)).float().mean())
    return result