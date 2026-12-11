from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corolct.data_utils import write_json
from corolct.metrics import interpolated_ap, rotated_iou_matrix


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Patient-level paired bootstrap for Base and CoroLCT mAP50.")
    parser.add_argument("--predictions", required=True, help="patient_predictions.json from evaluate_detection.py")
    parser.add_argument("--output", required=True)
    parser.add_argument("--replicates", type=int, default=10000)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    parser.add_argument("--seed", type=int, default=2027)
    return parser.parse_args()


def prepare_case(
    case: Dict[str, Any],
    prediction_key: str,
    iou_threshold: float,
) -> Dict[str, Any]:
    confidences: List[float] = []
    true_positive: List[float] = []
    false_positive: List[float] = []
    target_count = 0
    for view in case["views"]:
        targets = view["target"]
        predictions = view[prediction_key]
        target_count += len(targets)
        if not predictions:
            continue
        order = np.argsort([-float(item.get("confidence", 1.0)) for item in predictions])
        ious = rotated_iou_matrix(predictions, targets)
        used_targets: set[int] = set()
        for prediction_index in order:
            confidence = float(predictions[prediction_index].get("confidence", 1.0))
            candidates = [index for index in range(len(targets)) if index not in used_targets]
            matched = False
            if candidates:
                best = max(candidates, key=lambda index: float(ious[prediction_index, index]))
                if float(ious[prediction_index, best]) >= iou_threshold:
                    used_targets.add(best)
                    matched = True
            confidences.append(confidence)
            true_positive.append(float(matched))
            false_positive.append(float(not matched))
    return {
        "confidence": np.asarray(confidences, dtype=np.float64),
        "tp": np.asarray(true_positive, dtype=np.float64),
        "fp": np.asarray(false_positive, dtype=np.float64),
        "targets": int(target_count),
    }


def map50_from_sample(prepared: List[Dict[str, Any]], indices: np.ndarray) -> float:
    selected = [prepared[int(index)] for index in indices]
    target_count = sum(item["targets"] for item in selected)
    if target_count == 0:
        return 0.0
    confidence = np.concatenate([item["confidence"] for item in selected])
    true_positive = np.concatenate([item["tp"] for item in selected])
    false_positive = np.concatenate([item["fp"] for item in selected])
    if confidence.size == 0:
        return 0.0
    order = np.argsort(-confidence, kind="stable")
    cumulative_tp = np.cumsum(true_positive[order])
    cumulative_fp = np.cumsum(false_positive[order])
    recall = cumulative_tp / max(target_count, 1)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1e-12)
    return interpolated_ap(recall, precision)


def interval(values: np.ndarray) -> List[float]:
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main() -> None:
    args = parse_args()
    with (ROOT / args.predictions).open("r", encoding="utf-8") as handle:
        cases = json.load(handle)
    if not cases:
        raise ValueError("No patient cases found")
    prepared_base = [
        prepare_case(case, "base_predictions", args.iou_threshold)
        for case in cases
    ]
    prepared_corolct = [
        prepare_case(case, "corolct_predictions", args.iou_threshold)
        for case in cases
    ]
    count = len(cases)
    full_indices = np.arange(count)
    point_base = map50_from_sample(prepared_base, full_indices)
    point_corolct = map50_from_sample(prepared_corolct, full_indices)

    generator = np.random.default_rng(args.seed)
    base_values = np.empty(args.replicates, dtype=np.float64)
    corolct_values = np.empty(args.replicates, dtype=np.float64)
    for replicate in range(args.replicates):
        indices = generator.integers(0, count, size=count)
        base_values[replicate] = map50_from_sample(prepared_base, indices)
        corolct_values[replicate] = map50_from_sample(prepared_corolct, indices)
    delta_values = corolct_values - base_values
    write_json(
        ROOT / args.output,
        {
            "patients": count,
            "replicates": args.replicates,
            "sampling_unit": "patient; all views and lesions retained together",
            "base_map50": {"value": point_base, "ci95": interval(base_values)},
            "corolct_map50": {"value": point_corolct, "ci95": interval(corolct_values)},
            "paired_delta_map50": {
                "value": point_corolct - point_base,
                "ci95": interval(delta_values),
                "probability_positive": float(np.mean(delta_values > 0.0)),
            },
        },
    )


if __name__ == "__main__":
    main()