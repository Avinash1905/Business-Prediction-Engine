"""Probability calibration diagnostics, Platt scaling, and isotonic PAV."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, List, Sequence, Tuple


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        exp_neg = math.exp(-z)
        return 1.0 / (1.0 + exp_neg)
    exp_pos = math.exp(z)
    return exp_pos / (1.0 + exp_pos)


def _validate_inputs(
    y_true: Sequence[int],
    y_prob: Sequence[float],
) -> Tuple[List[int], List[float]]:
    if len(y_true) == 0:
        raise ValueError("Input sequences must not be empty.")
    if len(y_true) != len(y_prob):
        raise ValueError("y_true and y_prob must have equal length.")
    labels = [int(y) for y in y_true]
    if any(y not in (0, 1) for y in labels):
        raise ValueError("y_true must contain only binary labels 0 and 1.")
    probs = [float(p) for p in y_prob]
    if any(not math.isfinite(p) for p in probs):
        raise ValueError("y_prob values must be finite.")
    return labels, probs


@dataclass(frozen=True)
class CalibrationBin:
    """Single bin of a reliability diagram."""

    bin_index: int
    lower: float
    upper: float
    count: int
    mean_confidence: float
    empirical_accuracy: float
    abs_gap: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


@dataclass(frozen=True)
class CalibrationReport:
    """Summary of calibration error metrics and reliability bins."""

    n_samples: int
    ece: float
    mce: float
    brier_reliability: float
    brier_resolution: float
    brier_uncertainty: float
    bins: List[CalibrationBin]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_samples": self.n_samples,
            "ece": self.ece,
            "mce": self.mce,
            "brier_reliability": self.brier_reliability,
            "brier_resolution": self.brier_resolution,
            "brier_uncertainty": self.brier_uncertainty,
            "bins": [b.to_dict() for b in self.bins],
        }


def reliability_diagram(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> List[CalibrationBin]:
    """Bin probabilities and compare predicted confidence vs empirical rate."""
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")
    labels, probs = _validate_inputs(y_true, y_prob)
    clipped = [min(max(p, 0.0), 1.0) for p in probs]

    if strategy == "uniform":
        edges = [i / n_bins for i in range(n_bins + 1)]
        assignments: List[List[Tuple[int, float]]] = [[] for _ in range(n_bins)]
        for yt, p in zip(labels, clipped):
            idx = min(int(p * n_bins), n_bins - 1)
            assignments[idx].append((yt, p))
    elif strategy == "quantile":
        order = sorted(zip(labels, clipped), key=lambda pair: pair[1])
        effective_bins = min(n_bins, len(order))
        assignments = []
        edges = [order[0][1]]
        for b in range(effective_bins):
            start = (b * len(order)) // effective_bins
            end = ((b + 1) * len(order)) // effective_bins
            chunk = order[start:end]
            assignments.append(chunk)
            edges.append(chunk[-1][1])
    else:
        raise ValueError(f"Unknown binning strategy: {strategy!r}.")

    bins: List[CalibrationBin] = []
    for idx, chunk in enumerate(assignments):
        lo, hi = edges[idx], edges[idx + 1]
        if not chunk:
            bins.append(CalibrationBin(idx, lo, hi, 0, 0.0, 0.0, 0.0))
            continue
        mean_conf = sum(p for _, p in chunk) / len(chunk)
        emp_rate = sum(y for y, _ in chunk) / len(chunk)
        bins.append(
            CalibrationBin(
                bin_index=idx,
                lower=lo,
                upper=hi,
                count=len(chunk),
                mean_confidence=mean_conf,
                empirical_accuracy=emp_rate,
                abs_gap=abs(mean_conf - emp_rate),
            )
        )
    return bins


def calibration_report(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> CalibrationReport:
    """Compute ECE, MCE, and Murphy Brier decomposition."""
    labels, probs = _validate_inputs(y_true, y_prob)
    bins = reliability_diagram(labels, probs, n_bins=n_bins, strategy=strategy)
    n = len(labels)
    base_rate = sum(labels) / n
    uncertainty = base_rate * (1.0 - base_rate)

    ece = sum((b.count / n) * b.abs_gap for b in bins if b.count > 0)
    mce = max((b.abs_gap for b in bins if b.count > 0), default=0.0)
    reliability = sum(
        (b.count / n) * (b.mean_confidence - b.empirical_accuracy) ** 2
        for b in bins
        if b.count > 0
    )
    resolution = sum(
        (b.count / n) * (b.empirical_accuracy - base_rate) ** 2
        for b in bins
        if b.count > 0
    )
    return CalibrationReport(
        n_samples=n,
        ece=ece,
        mce=mce,
        brier_reliability=reliability,
        brier_resolution=resolution,
        brier_uncertainty=uncertainty,
        bins=bins,
    )


def expected_calibration_error(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
    strategy: str = "uniform",
) -> float:
    """Compute Expected Calibration Error (ECE)."""
    return calibration_report(y_true, y_prob, n_bins=n_bins, strategy=strategy).ece


class PlattCalibrator:
    """Sigmoid (Platt) scaling fitted via damped Newton-Raphson updates."""

    def __init__(self, max_iter: int = 100, tol: float = 1e-8) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.coef_: float = 1.0
        self.intercept_: float = 0.0
        self._fitted = False

    def fit(self, scores: Sequence[float], y_true: Sequence[int]) -> "PlattCalibrator":
        labels, xs = _validate_inputs(y_true, scores)
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos == 0 or n_neg == 0:
            raise ValueError("Platt calibration requires both classes in y_true.")

        # Platt Bayesian target smoothing to prevent overfitting.
        hi_target = (n_pos + 1.0) / (n_pos + 2.0)
        lo_target = 1.0 / (n_neg + 2.0)
        targets = [hi_target if y == 1 else lo_target for y in labels]

        a = 0.0
        b = math.log((n_pos + 1.0) / (n_neg + 1.0))

        for _ in range(self.max_iter):
            g_a = g_b = 0.0
            h_aa = h_ab = h_bb = 1e-6  # L2 damping for numerical stability
            for x, t in zip(xs, targets):
                p = _sigmoid(a * x + b)
                diff = p - t
                w = p * (1.0 - p)
                g_a += diff * x
                g_b += diff
                h_aa += w * x * x
                h_ab += w * x
                h_bb += w

            det = h_aa * h_bb - h_ab * h_ab
            if abs(det) < 1e-18:
                break
            step_a = (h_bb * g_a - h_ab * g_b) / det
            step_b = (-h_ab * g_a + h_aa * g_b) / det

            a -= step_a
            b -= step_b
            if max(abs(step_a), abs(step_b)) < self.tol:
                break

        self.coef_ = a
        self.intercept_ = b
        self._fitted = True
        return self

    def predict_proba(self, scores: Sequence[float]) -> List[float]:
        if not self._fitted:
            raise RuntimeError("PlattCalibrator must be fitted before prediction.")
        return [_sigmoid(self.coef_ * float(s) + self.intercept_) for s in scores]


class IsotonicCalibrator:
    """Non-parametric monotonic calibrator using Pool Adjacent Violators (PAV)."""

    def __init__(self, out_of_bounds: str = "clip") -> None:
        if out_of_bounds not in ("clip", "raise"):
            raise ValueError("out_of_bounds must be 'clip' or 'raise'.")
        self.out_of_bounds = out_of_bounds
        self._x_knots: List[float] = []
        self._y_knots: List[float] = []
        self._fitted = False

    def fit(self, scores: Sequence[float], y_true: Sequence[int]) -> "IsotonicCalibrator":
        labels, xs = _validate_inputs(y_true, scores)
        pairs = sorted(zip(xs, labels), key=lambda item: item[0])

        # Group duplicate x-values before PAV.
        blocks: List[List[float]] = []  # [sum_y, count, x_min, x_max]
        for x, y in pairs:
            if blocks and blocks[-1][3] == x:
                blocks[-1][0] += y
                blocks[-1][1] += 1.0
            else:
                blocks.append([float(y), 1.0, x, x])

        # Pool adjacent violators to enforce non-decreasing block means.
        merged: List[List[float]] = []
        for block in blocks:
            merged.append(block)
            while len(merged) >= 2:
                prev_mean = merged[-2][0] / merged[-2][1]
                curr_mean = merged[-1][0] / merged[-1][1]
                if prev_mean <= curr_mean:
                    break
                last = merged.pop()
                merged[-1][0] += last[0]
                merged[-1][1] += last[1]
                merged[-1][3] = last[3]

        self._x_knots = []
        self._y_knots = []
        for sum_y, count, x_min, x_max in merged:
            mean_y = min(max(sum_y / count, 0.0), 1.0)
            self._x_knots.append(0.5 * (x_min + x_max))
            self._y_knots.append(mean_y)

        self._fitted = True
        return self

    def _interp(self, x: float) -> float:
        xs, ys = self._x_knots, self._y_knots
        if x <= xs[0]:
            if x < xs[0] and self.out_of_bounds == "raise":
                raise ValueError(f"Score {x} is below fitted domain [{xs[0]}, {xs[-1]}].")
            return ys[0]
        if x >= xs[-1]:
            if x > xs[-1] and self.out_of_bounds == "raise":
                raise ValueError(f"Score {x} is above fitted domain [{xs[0]}, {xs[-1]}].")
            return ys[-1]

        lo, hi = 0, len(xs) - 1
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if xs[mid] <= x:
                lo = mid
            else:
                hi = mid
        span = xs[hi] - xs[lo]
        if span == 0.0:
            return ys[lo]
        t = (x - xs[lo]) / span
        return ys[lo] + t * (ys[hi] - ys[lo])

    def predict_proba(self, scores: Sequence[float]) -> List[float]:
        if not self._fitted:
            raise RuntimeError("IsotonicCalibrator must be fitted before prediction.")
        return [self._interp(float(s)) for s in scores]
