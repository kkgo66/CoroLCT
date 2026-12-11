from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corolct.checkpoint import load_model
from corolct.data_utils import tensor_to_annotations, write_json
from corolct.datasets import CaseDataset, collate_cases, move_batch_to_device
from corolct.metrics import detection_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Base and CoroLCT on the same patient-level cohort.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--ap-confidence-threshold", type=float, default=0.001)
    parser.add_argument("--nms-iou-threshold", type=float, default=0.50)
    parser.add_argument("--iou-threshold", type=float, default=0.50)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model, _ = load_model(ROOT / args.checkpoint, device=device, stage="inference")
    model.eval()
    dataset = CaseDataset(
        ROOT / args.manifest,
        ROOT / args.data_root,
        image_size=args.image_size,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_cases)
    base_predictions: List[List[Dict[str, float]]] = []
    corolct_predictions: List[List[Dict[str, float]]] = []
    targets: List[List[Dict[str, float]]] = []
    case_records: List[Dict[str, Any]] = []

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        result = model.forward_multiview(batch["images"], batch["view_mask"], force_transport=True)
        base_decoded = model.detector.decode(
            result["base_output"],
            image_size=args.image_size,
            confidence_threshold=args.ap_confidence_threshold,
            nms_iou_threshold=args.nms_iou_threshold,
        )
        corolct_decoded = model.detector.decode(
            result["output"],
            image_size=args.image_size,
            confidence_threshold=args.ap_confidence_threshold,
            nms_iou_threshold=args.nms_iou_threshold,
        )
        valid_views = int(batch["view_mask"][0].sum().item())
        views: List[Dict[str, Any]] = []
        for view_index in range(valid_views):
            target = tensor_to_annotations(batch["annotations"][0][view_index])
            base = base_decoded[view_index]
            corolct = corolct_decoded[view_index]
            base_predictions.append(base)
            corolct_predictions.append(corolct)
            targets.append(target)
            views.append(
                {
                    "view_id": batch["view_ids"][0][view_index],
                    "target": target,
                    "base_predictions": base,
                    "corolct_predictions": corolct,
                }
            )
        case_records.append(
            {
                "case_id": batch["case_id"][0],
                "territory": batch["territory"][0],
                "views": views,
            }
        )

    metric_kwargs = {
        "confidence_threshold": args.confidence_threshold,
        "iou_threshold": args.iou_threshold,
    }
    summary = {
        "cases": len(case_records),
        "views": len(targets),
        "base": detection_metrics(base_predictions, targets, **metric_kwargs),
        "corolct": detection_metrics(corolct_predictions, targets, **metric_kwargs),
        "settings": {
            "confidence_threshold": args.confidence_threshold,
            "iou_threshold": args.iou_threshold,
            "nms_iou_threshold": args.nms_iou_threshold,
        },
    }
    output_dir = ROOT / args.output_dir
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "patient_predictions.json", case_records)


if __name__ == "__main__":
    main()