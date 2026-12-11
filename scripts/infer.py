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
from corolct.data_utils import write_jsonl
from corolct.datasets import CaseDataset, collate_cases, move_batch_to_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CoroLCT on anonymized case-level multi-view data.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--max-views", type=int, default=0)
    parser.add_argument("--confidence-threshold", type=float, default=0.25)
    parser.add_argument("--nms-iou-threshold", type=float, default=0.50)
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
        max_views=args.max_views,
        random_views=False,
    )
    loader = DataLoader(dataset, batch_size=1, shuffle=False, collate_fn=collate_cases)
    rows: List[Dict[str, Any]] = []
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        result = model.forward_multiview(batch["images"], batch["view_mask"], force_transport=True)
        decoded = model.detector.decode(
            result["output"],
            image_size=args.image_size,
            confidence_threshold=args.confidence_threshold,
            nms_iou_threshold=args.nms_iou_threshold,
        )
        valid_views = int(batch["view_mask"][0].sum().item())
        rows.append(
            {
                "case_id": batch["case_id"][0],
                "territory": batch["territory"][0],
                "views": [
                    {
                        "view_id": batch["view_ids"][0][view_index],
                        "predictions": decoded[view_index],
                    }
                    for view_index in range(valid_views)
                ],
            }
        )
    write_jsonl(ROOT / args.output, rows)


if __name__ == "__main__":
    main()