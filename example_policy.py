"""Example policy — replace with your model."""

import numpy as np


class Policy:
    def __init__(self, checkpoint_path: str, device: str):
        pass  # load your model here

    def predict(self, frames: list[np.ndarray]) -> tuple[float, float]:
        # frames: 8 RGB uint8 (H,W,3) arrays
        # return (curvature 1/m, aEgo m/s²)
        return 0.0, 0.0
