from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import torch

from .model import CoroLCT


def save_checkpoint(
    path: str | Path,
    model: CoroLCT,
    epoch: int,
    stage: str,
    metrics: Dict[str, Any],
    config: Dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": int(epoch),
            "stage": str(stage),
            "model_config": model.model_config(),
            "model_state": model.state_dict(),
            "metrics": metrics,
            "config": config,
        },
        path,
    )


def load_model(
    path: str | Path,
    device: str | torch.device = "cpu",
    stage: str = "inference",
) -> tuple[CoroLCT, Dict[str, Any]]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = CoroLCT(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.set_training_stage(stage)
    model.to(torch.device(device))
    return model, checkpoint