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
from corolct.data_utils import write_json
from corolct.datasets import AssociationPairDataset, collate_association_pairs
from corolct.metrics import correspondence_metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the CoroLCT association module on known point pairs.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--image-size", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=2)
    return parser.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model, _ = load_model(ROOT / args.checkpoint, device=device, stage="inference")
    model.eval()
    dataset = AssociationPairDataset(
        ROOT / args.manifest,
        ROOT / args.data_root,
        image_size=args.image_size,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_association_pairs,
    )
    all_predictions: List[torch.Tensor] = []
    all_targets: List[torch.Tensor] = []
    pair_rows: List[Dict[str, Any]] = []

    for batch in loader:
        images = batch["images"].to(device, non_blocking=True)
        view_mask = batch["view_mask"].to(device, non_blocking=True)
        result = model.forward_multiview(images, view_mask, force_transport=True)
        association = result["pair_associations"][(0, 1)]
        for batch_index, record in enumerate(batch["keypoint_records"]):
            points_a = torch.as_tensor(record["points_a"], dtype=torch.float32)
            points_b = torch.as_tensor(record["points_b"], dtype=torch.float32)
            predicted_b = model.association.predict_points(
                association,
                points_a,
                batch_index=batch_index,
                direction="a_to_b",
            ).cpu()
            predicted_a = model.association.predict_points(
                association,
                points_b,
                batch_index=batch_index,
                direction="b_to_a",
            ).cpu()
            predictions = torch.cat([predicted_b, predicted_a], dim=0)
            targets = torch.cat([points_b, points_a], dim=0)
            metrics = correspondence_metrics(predictions, targets, args.image_size)
            pair_rows.append({"pair_id": batch["pair_id"][batch_index], **metrics})
            all_predictions.append(predictions)
            all_targets.append(targets)

    summary = correspondence_metrics(
        torch.cat(all_predictions, dim=0) if all_predictions else torch.zeros((0, 2)),
        torch.cat(all_targets, dim=0) if all_targets else torch.zeros((0, 2)),
        args.image_size,
    )
    write_json(
        ROOT / args.output,
        {
            "pairs": len(dataset),
            "directions": "A-to-B and B-to-A",
            "metrics": summary,
            "per_pair": pair_rows,
        },
    )


if __name__ == "__main__":
    main()