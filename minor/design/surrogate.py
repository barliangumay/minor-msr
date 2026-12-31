"""Stand-in for a slow, noisy calculation, with an error measured on points left out."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

CHUNK = 20000  # points evaluated at once


class Kriging:
    """Linear trend plus a Gaussian process with one length per input (universal kriging).

    `sigma` is the known noise of the output; noise beyond it is fitted. `shape` holds the
    logarithms of process size, extra noise and lengths; it is found by restricted likelihood.
    """

    def __init__(self, inputs, output, sigma=None, shape=None):
        x = np.atleast_2d(np.asarray(inputs, dtype=float))
        y = np.asarray(output, dtype=float)
        if len(y) < 2 * (x.shape[1] + 1):
            raise ValueError(f"{len(y)} points are too few for {x.shape[1]} inputs")
        self.low, self.high = x.min(axis=0), x.max(axis=0)
        self.known = np.zeros(len(y)) if sigma is None else np.asarray(sigma, dtype=float)
        self.z = self._scaled(x)
        trend = self._trend(self.z)
        self.shape = self._find_shape(trend, y) if shape is None else np.asarray(shape)

        self.factor = cho_factor(self._covariance(self.shape), lower=True)
        inverse = cho_solve(self.factor, np.eye(len(y)))
        self._gram = trend.T @ inverse @ trend
        self.slope = np.linalg.solve(self._gram, trend.T @ inverse @ y)
        self.weights = inverse @ (y - trend @ self.slope)
        # each point predicted without it, at the same shape
        removed = inverse - inverse @ trend @ np.linalg.solve(self._gram, trend.T @ inverse)
        self.left_out = self.weights / np.diag(removed)
        self.error = float(np.sqrt(np.mean(self.left_out**2)))
        self._trend_at_points = trend

    def _scaled(self, x):
        return 2 * (np.asarray(x, dtype=float) - self.low) / (self.high - self.low) - 1

    @staticmethod
    def _trend(z):
        return np.concatenate([np.ones((len(z), 1)), z], axis=1)

    @staticmethod
    def _kernel(a, b, shape):
        a, b = a / np.exp(shape[2:]), b / np.exp(shape[2:])
        square = (a**2).sum(1)[:, None] + (b**2).sum(1) - 2 * a @ b.T
        return np.exp(2 * shape[0] - np.maximum(square, 0) / 2)

    def _covariance(self, shape):
        size = np.exp(2 * shape[0])
        noise = self.known**2 + np.exp(2 * shape[1]) + 1e-10 * size
        return self._kernel(self.z, self.z, shape) + np.diag(noise)

    def _find_shape(self, trend, y):
        # an output that does not vary still needs a size
        spread = np.log(max(y.std(), 1e-6 * np.abs(y).max()) or 1.0)

        def cost(shape):
            try:
                factor = cho_factor(self._covariance(shape), lower=True)
            except np.linalg.LinAlgError:
                return 1e10
            solved = cho_solve(factor, trend)
            gram = trend.T @ solved
            rest = y - trend @ np.linalg.solve(gram, solved.T @ y)
            return (rest @ cho_solve(factor, rest) / 2 + np.log(np.diag(factor[0])).sum()
                    + np.linalg.slogdet(gram)[1] / 2)

        inputs = trend.shape[1] - 1
        bounds = [(spread - 5, spread + 5), (spread - 12, spread + 1)] + [(-1.5, 4.0)] * inputs
        starts = [np.r_[spread + a, spread - 4, np.full(inputs, b)]
                  for a in (-1.0, 1.0) for b in (0.3, 1.5)]
        found = [minimize(cost, s, method="L-BFGS-B", bounds=bounds) for s in starts]
        return min(found, key=lambda f: f.fun).x

    def __call__(self, inputs):
        z = self._scaled(inputs)
        out = self._trend(z) @ self.slope
        for i in range(0, len(z), CHUNK):
            out[i:i + CHUNK] += self._kernel(z[i:i + CHUNK], self.z, self.shape) @ self.weights
        return out

    def deviation(self, inputs):
        """Standard deviation of the value at these points, without the noise of a new sample."""
        z = self._scaled(inputs)
        out = np.empty(len(z))
        for i in range(0, len(z), CHUNK):
            part = z[i:i + CHUNK]
            across = self._kernel(part, self.z, self.shape)
            half = solve_triangular(self.factor[0], across.T, lower=True)
            trend = self._trend(part) - across @ cho_solve(self.factor, self._trend_at_points)
            extra = (trend * np.linalg.solve(self._gram, trend.T).T).sum(1)
            out[i:i + CHUNK] = np.exp(2 * self.shape[0]) - (half**2).sum(0) + extra
        return np.sqrt(np.maximum(out, 0))


def pareto(costs) -> np.ndarray:
    """Mask of the rows that no other row beats in every column (all to be small)."""
    costs = np.asarray(costs, dtype=float)
    order = np.lexsort(costs.T[::-1])
    keep = np.zeros(len(costs), dtype=bool)
    front = np.empty((0, costs.shape[1]))
    for index in order:
        row = costs[index]
        if not (np.all(front <= row, axis=1) & np.any(front < row, axis=1)).any():
            keep[index] = True
            front = np.vstack([front, row])
    return keep
