"""Reduced-order model: proper orthogonal decomposition of snapshots, the amplitudes
interpolated between the parameter points with radial basis functions."""

import numpy as np
from scipy.interpolate import RBFInterpolator


class ReducedModel:
    def __init__(self, ranges: dict, points: list, snapshots: np.ndarray, energy: float = 1e-10):
        """`snapshots[i]` is the field at `points[i]` = {name: value}. Modes are kept until
        the part of the variance left out is below `energy`."""
        self.ranges = ranges
        self.shape = snapshots.shape[1:]
        flat = snapshots.reshape(len(points), -1)
        self.mean = flat.mean(axis=0)
        u, s, vt = np.linalg.svd(flat - self.mean, full_matrices=False)
        left = 1 - np.cumsum(s**2) / (s**2).sum()
        self.modes = int(np.searchsorted(-left, -energy) + 1)
        self.basis = vt[: self.modes]
        self.amplitudes = RBFInterpolator(
            np.array([self._scaled(p) for p in points]), u[:, : self.modes] * s[: self.modes],
            kernel="cubic",
        )

    def _scaled(self, point: dict) -> list:
        return [(point[n] - low) / (high - low) for n, (low, high) in self.ranges.items()]

    def __call__(self, point: dict) -> np.ndarray:
        for name, (low, high) in self.ranges.items():
            if not low <= point[name] <= high:
                raise ValueError(f"{name} = {point[name]} is outside the range {low} to {high}")
        amplitudes = self.amplitudes(np.array([self._scaled(point)]))[0]
        return (self.mean + amplitudes @ self.basis).reshape(self.shape)
