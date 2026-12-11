from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from corolct.data_utils import make_yolo_batch, trainable_parameters
from corolct.model import CoroLCT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Small tensor-only CoroLCT smoke test.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--image-size", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device(args.device)
    model = CoroLCT(pretrained_weights=None).to(device)
    stage_counts = {}
    for stage in ("detector", "association", "transport", "inference"):
        model.set_training_stage(stage)
        stage_counts[stage] = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)

    images = torch.rand(1, 2, 3, args.image_size, args.image_size, device=device)
    view_mask = torch.ones((1, 2), dtype=torch.bool, device=device)
    keypoints = [{
        "batch_index": 0,
        "view_a": 0,
        "view_b": 1,
        "points_a": [[0.35, 0.45]],
        "points_b": [[0.40, 0.42]],
        "weights": [1.0],
    }]

    model.set_training_stage("association")
    model.train()
    model.detector.eval()
    association_result = model.forward_multiview(
        images,
        view_mask,
        keypoint_records=keypoints,
        force_transport=False,
    )
    association_loss = association_result["association_loss"]["loss"]
    association_loss.backward()
    association_has_gradient = any(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in trainable_parameters(model)
    )
    model.zero_grad(set_to_none=True)

    model.set_training_stage("transport")
    model.train()
    model.detector.eval()
    transport_result = model.forward_multiview(images, view_mask, force_transport=True)
    annotations = [
        torch.tensor([[0.0, 0.50, 0.50, 0.20, 0.10, 0.20, 1.0]], device=device),
        torch.tensor([[0.0, 0.55, 0.52, 0.18, 0.09, 0.25, 1.0]], device=device),
    ]
    transport_loss = model.detector.loss(
        transport_result["output"],
        make_yolo_batch(images.flatten(0, 1), annotations),
    )["total"]
    transport_loss.backward()
    transport_has_gradient = any(
        parameter.grad is not None and bool(torch.isfinite(parameter.grad).all())
        for parameter in trainable_parameters(model)
    )

    report = {
        "parameters": model.parameter_counts()["total"],
        "stage_trainable_parameters": stage_counts,
        "association_loss_finite": bool(torch.isfinite(association_loss)),
        "association_has_gradient": association_has_gradient,
        "transport_loss_finite": bool(torch.isfinite(transport_loss)),
        "transport_has_gradient": transport_has_gradient,
        "feature_levels": len(transport_result["enhanced_features"]),
        "view_pairs": len(transport_result["pair_associations"]),
    }
    print(json.dumps(report, indent=2))
    if not all(
        [
            report["association_loss_finite"],
            report["association_has_gradient"],
            report["transport_loss_finite"],
            report["transport_has_gradient"],
        ]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()