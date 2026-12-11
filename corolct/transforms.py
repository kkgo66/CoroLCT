from __future__ import annotations

from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch


def preprocess_image(image: np.ndarray, image_size: int = 512) -> np.ndarray:
    """Convert a CAG image to the 3-channel 512 x 512 detector input."""
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(image, (int(image_size), int(image_size)), interpolation=cv2.INTER_LINEAR)
    return cv2.cvtColor(resized, cv2.COLOR_GRAY2RGB)


def load_image(path: str | Path, image_size: int = 512) -> Tuple[np.ndarray, torch.Tensor]:
    path = Path(path)
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Unable to read image: {path}")
    processed = preprocess_image(image, image_size=image_size)
    tensor = torch.from_numpy(processed).permute(2, 0, 1).contiguous().float() / 255.0
    return processed, tensor