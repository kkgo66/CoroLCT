from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Sequence

import torch
import torch.nn as nn
from ultralytics import YOLO
from ultralytics.nn.tasks import OBBModel
from ultralytics.utils.nms import non_max_suppression


def detection_output_info(output: Any) -> Dict[str, Any]:
    """Return the Ultralytics auxiliary output that contains neck features."""
    if isinstance(output, tuple):
        return output[1]
    return output


class OBBDetector(nn.Module):
    """YOLOv8 detector used as CoroLCT's shared feature extractor and OBB head."""

    def __init__(
        self,
        num_classes: int = 1,
        yolo_cfg: str = "yolov8s-obb.yaml",
        pretrained_weights: str | None = None,
        box_gain: float = 7.5,
        cls_gain: float = 0.5,
        dfl_gain: float = 1.5,
        angle_gain: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.yolo_cfg = str(yolo_cfg)
        self.model = OBBModel(self.yolo_cfg, ch=3, nc=self.num_classes, verbose=False)
        self.model.args = SimpleNamespace(
            box=float(box_gain),
            cls=float(cls_gain),
            dfl=float(dfl_gain),
            angle=float(angle_gain),
        )
        self.pretrained_report: Dict[str, Any] | None = None
        if pretrained_weights:
            self.pretrained_report = self.load_pretrained(pretrained_weights)

    @property
    def feature_channels(self) -> List[int]:
        head = self.model.model[-1]
        return [int(branch[0].conv.in_channels) for branch in head.cv2]

    def load_pretrained(self, weights: str) -> Dict[str, Any]:
        """Load shape-compatible parameters from an Ultralytics checkpoint."""
        source_state = YOLO(weights).model.state_dict()
        target_state = self.model.state_dict()
        compatible = {
            key: value
            for key, value in source_state.items()
            if key in target_state and target_state[key].shape == value.shape
        }
        target_state.update(compatible)
        self.model.load_state_dict(target_state, strict=True)
        return {
            "weights": str(weights),
            "loaded": len(compatible),
            "source": len(source_state),
            "target": len(target_state),
        }

    def forward(self, images: torch.Tensor) -> Any:
        return self.model(images)

    def neck_features(self, output: Any) -> List[torch.Tensor]:
        info = detection_output_info(output)
        if "feats" not in info:
            raise RuntimeError("Ultralytics output does not contain neck features")
        return list(info["feats"])

    def run_head(self, features: Sequence[torch.Tensor]) -> Any:
        return self.model.model[-1](list(features))

    def loss(self, output: Any, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        loss_vector, items = self.model.loss(batch, output)
        total = loss_vector.sum()
        zero = torch.zeros((), device=total.device)
        return {
            "total": total,
            "box": items[0].detach() if items.numel() > 0 else zero,
            "cls": items[1].detach() if items.numel() > 1 else zero,
            "dfl": items[2].detach() if items.numel() > 2 else zero,
            "angle": items[3].detach() if items.numel() > 3 else zero,
        }

    def decode(
        self,
        output: Any,
        image_size: int,
        confidence_threshold: float = 0.25,
        nms_iou_threshold: float = 0.50,
        max_detections: int = 300,
    ) -> List[List[Dict[str, float]]]:
        """Decode OBB predictions to normalized xywhr dictionaries."""
        if not isinstance(output, tuple):
            raise ValueError("decode expects output produced while the model is in evaluation mode")
        predictions = output[0]
        nms_output = non_max_suppression(
            predictions,
            conf_thres=float(confidence_threshold),
            iou_thres=float(nms_iou_threshold),
            max_det=int(max_detections),
            nc=self.num_classes,
            rotated=True,
        )
        scale = float(image_size)
        decoded: List[List[Dict[str, float]]] = []
        for detections in nms_output:
            items: List[Dict[str, float]] = []
            for row in detections.detach().cpu().tolist():
                x, y, width, height, confidence, class_id, angle = row[:7]
                items.append(
                    {
                        "class_id": int(class_id),
                        "cx": max(0.0, min(1.0, x / scale)),
                        "cy": max(0.0, min(1.0, y / scale)),
                        "width": max(0.0, min(1.0, width / scale)),
                        "height": max(0.0, min(1.0, height / scale)),
                        "angle": float(angle),
                        "confidence": float(confidence),
                    }
                )
            decoded.append(items)
        return decoded