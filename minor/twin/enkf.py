"""Ensemble Kalman filter with perturbed observations (Evensen)."""

import numpy as np


def update(states, observed, measurement, sigma, generator, inflation: float = 1.0) -> np.ndarray:
    """New states (members, n). `observed` (members, p) is what each member says the sensors
    read, `measurement` (p,) what they read; a sensor that reads nan is left out."""
    if len(states) < 2:
        raise ValueError(f"the filter needs at least 2 members, got {len(states)}")
    works = np.isfinite(measurement)
    if not works.any():
        return states
    observed, measurement, sigma = observed[:, works], measurement[works], sigma[works]
    mean = states.mean(axis=0)
    spread = (states - mean) * inflation
    states = mean + spread
    seen = (observed - observed.mean(axis=0)) * inflation
    observed = observed.mean(axis=0) + seen
    members = len(states)
    covariance = seen.T @ seen / (members - 1) + np.diag(sigma**2)
    gain = np.linalg.solve(covariance, seen.T @ spread / (members - 1)).T
    noisy = measurement + sigma * generator.standard_normal(observed.shape)
    return states + (noisy - observed) @ gain.T
