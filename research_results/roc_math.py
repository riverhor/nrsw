"""Source-balanced, tie-aware geometry for fitted and averaged ROC curves."""
from dataclasses import dataclass
import numpy as np

TARGETS = np.array([1, 5, 10])


@dataclass
class Curve:
    """Lower and upper endpoints at each false-positive rate keep vertical jumps."""

    x: np.ndarray
    lower: np.ndarray
    upper: np.ndarray

    def sides(self, at):
        at = np.asarray(at)
        end = self.x.searchsorted(at)
        start = np.maximum(end - 1, 0)
        width = self.x[end] - self.x[start]
        fraction = np.divide(at - self.x[start], width, out=np.zeros_like(width), where=width > 0)
        level = self.upper[start] + fraction * (self.lower[end] - self.upper[start])
        on_knot = self.x[end] == at
        return np.where(on_knot, self.lower[end], level), np.where(on_knot, self.upper[end], level)

    def area(self):
        return float(np.sum(np.diff(self.x) * (self.upper[:-1] + self.lower[1:]) * 0.5))

    def vertices(self):
        x = self.x.repeat(2)
        y = np.column_stack((self.lower, self.upper)).ravel()
        keep = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1])]
        return x[keep], y[keep]


def weights_for_groups(labels, groups):
    """Give one unit to every contributing source within each class."""
    w = np.zeros(len(labels), dtype=np.int64)
    counts = []
    for label in (0, 1):
        select = labels == label
        size = np.bincount(groups[select])
        counts.append(int(np.count_nonzero(size)))
        scale = int(np.lcm.reduce(np.unique(size[size > 0])))
        if counts[-1] * scale >= np.iinfo(np.int64).max:
            raise ArithmeticError("Source counts exceed the integer weight precision.")
        w[select] = scale // size[groups[select]]
    return w, counts


def fit_curve(score, labels, weights):
    if not np.isfinite(score).all():
        raise ValueError("Non-finite held-out score.")
    # A threshold admits all examples with an equal score together.
    order = np.argsort(-score, kind="stable")
    last = np.r_[score[order][1:] != score[order][:-1], True]
    real_mass = np.r_[0, np.cumsum(weights[order] * (labels[order] == 0))[last]]
    fake_mass = np.r_[0, np.cumsum(weights[order] * (labels[order] == 1))[last]]
    x, first, repeats = np.unique(real_mass, return_index=True, return_counts=True)
    y = fake_mass / fake_mass[-1]
    return Curve(x / real_mass[-1], y[first], y[first + repeats - 1])


def mean_curve(curves, masses):
    """Average the two sides at every fit-specific knot and each displayed target."""
    grid = np.unique(np.concatenate([c.x for c in curves] + [np.r_[TARGETS / 100, 0.15]]))
    lower, upper = zip(*(c.sides(grid) for c in curves))
    lower = np.clip(np.average(lower, axis=0, weights=masses), 0.0, 1.0)
    upper = np.clip(np.average(upper, axis=0, weights=masses), 0.0, 1.0)
    # The unsuccessful and fully permissive thresholds have these exact endpoints in every fit.
    lower[0], upper[-1] = 0.0, 1.0
    return Curve(grid, lower, upper)
