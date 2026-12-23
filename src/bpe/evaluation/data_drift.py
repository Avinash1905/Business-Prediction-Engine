"""Data drift detection via PSI, two-sample KS test, JS divergence, and Wasserstein."""

from __future__ import annotations

import bisect
import math
from collections import Counter
from dataclasses import asdict, dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple


def _quantile_edges(values: Sequence[float], n_bins: int) -> List[float]:
    sorted_v = sorted(values)
    n = len(sorted_v)
    edges = [sorted_v[0]]
    for b in range(1, n_bins):
        pos = (b * (n - 1)) / n_bins
        lo = int(math.floor(pos))
        hi = min(lo + 1, n - 1)
        frac = pos - lo
        edges.append(sorted_v[lo] + frac * (sorted_v[hi] - sorted_v[lo]))
    edges.append(sorted_v[-1])
    # Deduplicate non-increasing boundaries.
    unique = [edges[0]]
    for e in edges[1:]:
        if e > unique[-1]:
            unique.append(e)
    return unique


def _bin_counts(values: Sequence[float], edges: Sequence[float]) -> List[int]:
    if len(edges) <= 1:
        return [len(values)]
    n_bins = len(edges) - 1
    counts = [0] * n_bins
    for v in values:
        idx = bisect.bisect_right(edges, v) - 1
        idx = max(0, min(idx, n_bins - 1))
        counts[idx] += 1
    return counts


def _to_probs(counts: Sequence[int], epsilon: float = 1e-6) -> List[float]:
    total = float(sum(counts))
    if total == 0.0:
        return [1.0 / len(counts)] * len(counts)
    raw = [max(c / total, epsilon) for c in counts]
    norm = sum(raw)
    return [p / norm for p in raw]


def population_stability_index(
    reference: Sequence[float],
    current: Sequence[float],
    n_bins: int = 10,
    strategy: str = "quantile",
    epsilon: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between two numeric samples."""
    if not reference or not current:
        raise ValueError("reference and current samples must not be empty.")
    if n_bins < 2:
        raise ValueError("n_bins must be >= 2.")
    ref = [float(x) for x in reference]
    cur = [float(x) for x in current]

    if strategy == "quantile":
        edges = _quantile_edges(ref, n_bins)
    elif strategy == "uniform":
        lo, hi = min(ref), max(ref)
        if lo == hi:
            edges = [lo]
        else:
            step = (hi - lo) / n_bins
            edges = [lo + i * step for i in range(n_bins + 1)]
    else:
        raise ValueError(f"Unsupported binning strategy: {strategy!r}.")

    ref_p = _to_probs(_bin_counts(ref, edges), epsilon=epsilon)
    cur_p = _to_probs(_bin_counts(cur, edges), epsilon=epsilon)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p))


def categorical_psi(
    reference: Sequence[str],
    current: Sequence[str],
    epsilon: float = 1e-6,
) -> float:
    """Compute PSI for categorical feature distributions."""
    if not reference or not current:
        raise ValueError("reference and current samples must not be empty.")
    ref_counts = Counter(reference)
    cur_counts = Counter(current)
    categories = sorted(set(ref_counts) | set(cur_counts))
    ref_p = _to_probs([ref_counts.get(c, 0) for c in categories], epsilon=epsilon)
    cur_p = _to_probs([cur_counts.get(c, 0) for c in categories], epsilon=epsilon)
    return sum((c - r) * math.log(c / r) for r, c in zip(ref_p, cur_p))


def _kolmogorov_survival(z: float) -> float:
    """Asymptotic survival function P(K >= z) for Kolmogorov distribution."""
    if z <= 0.0:
        return 1.0
    total = 0.0
    for k in range(1, 100):
        term = ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (z * z))
        total += term
        if abs(term) < 1e-12:
            break
    return min(max(2.0 * total, 0.0), 1.0)


def ks_two_sample(
    reference: Sequence[float],
    current: Sequence[float],
) -> Tuple[float, float]:
    """Compute two-sample Kolmogorov-Smirnov statistic and asymptotic p-value."""
    if not reference or not current:
        raise ValueError("reference and current samples must not be empty.")
    s1 = sorted(float(x) for x in reference)
    s2 = sorted(float(x) for x in current)
    n1, n2 = len(s1), len(s2)

    i = j = 0
    max_diff = 0.0
    while i < n1 and j < n2:
        val = s1[i] if s1[i] <= s2[j] else s2[j]
        while i < n1 and s1[i] == val:
            i += 1
        while j < n2 and s2[j] == val:
            j += 1
        diff = abs((i / n1) - (j / n2))
        if diff > max_diff:
            max_diff = diff

    en = math.sqrt((n1 * n2) / (n1 + n2))
    z = (en + 0.12 + 0.11 / en) * max_diff
    p_val = _kolmogorov_survival(z)
    return max_diff, p_val


def jensen_shannon_divergence(
    reference: Sequence[float],
    current: Sequence[float],
    n_bins: int = 10,
    epsilon: float = 1e-9,
) -> float:
    """Compute Jensen-Shannon divergence (base-2, bounded in [0, 1])."""
    if not reference or not current:
        raise ValueError("reference and current samples must not be empty.")
    ref = [float(x) for x in reference]
    cur = [float(x) for x in current]
    lo = min(min(ref), min(cur))
    hi = max(max(ref), max(cur))
    if lo == hi:
        return 0.0
    step = (hi - lo) / n_bins
    edges = [lo + i * step for i in range(n_bins + 1)]
    p = _to_probs(_bin_counts(ref, edges), epsilon=epsilon)
    q = _to_probs(_bin_counts(cur, edges), epsilon=epsilon)
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]

    kl_pm = sum(pi * math.log2(pi / mi) for pi, mi in zip(p, m) if pi > 0.0)
    kl_qm = sum(qi * math.log2(qi / mi) for qi, mi in zip(q, m) if qi > 0.0)
    return max(0.0, min(0.5 * (kl_pm + kl_qm), 1.0))


def wasserstein_1d(
    reference: Sequence[float],
    current: Sequence[float],
) -> float:
    """Compute exact 1D Wasserstein-1 (earth mover's) distance."""
    if not reference or not current:
        raise ValueError("reference and current samples must not be empty.")
    s1 = sorted(float(x) for x in reference)
    s2 = sorted(float(x) for x in current)
    n1, n2 = len(s1), len(s2)
    events = sorted(set(s1) | set(s2))
    if len(events) <= 1:
        return 0.0

    distance = 0.0
    i = j = 0
    for idx in range(len(events) - 1):
        x = events[idx]
        while i < n1 and s1[i] <= x:
            i += 1
        while j < n2 and s2[j] <= x:
            j += 1
        cdf1 = i / n1
        cdf2 = j / n2
        distance += abs(cdf1 - cdf2) * (events[idx + 1] - x)
    return distance


@dataclass(frozen=True)
class FeatureDriftResult:
    """Drift assessment for a single numeric feature."""

    feature: str
    psi: float
    ks_statistic: float
    ks_p_value: float
    js_divergence: float
    wasserstein: float
    severity: str
    drifted: bool

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class DriftReport:
    """Dataset-level drift report across monitored features."""

    n_features: int
    n_drifted: int
    drift_share: float
    dataset_drifted: bool
    features: Dict[str, FeatureDriftResult]

    def to_dict(self) -> Dict[str, object]:
        return {
            "n_features": self.n_features,
            "n_drifted": self.n_drifted,
            "drift_share": self.drift_share,
            "dataset_drifted": self.dataset_drifted,
            "features": {k: v.to_dict() for k, v in self.features.items()},
        }


class DataDriftDetector:
    """Monitors numeric feature distributions against a baseline snapshot."""

    def __init__(
        self,
        psi_moderate: float = 0.1,
        psi_severe: float = 0.25,
        ks_alpha: float = 0.05,
        js_threshold: float = 0.1,
        dataset_drift_share: float = 0.3,
        n_bins: int = 10,
    ) -> None:
        self.psi_moderate = psi_moderate
        self.psi_severe = psi_severe
        self.ks_alpha = ks_alpha
        self.js_threshold = js_threshold
        self.dataset_drift_share = dataset_drift_share
        self.n_bins = n_bins
        self._reference: Dict[str, List[float]] = {}

    def fit(self, reference_data: Mapping[str, Sequence[float]]) -> "DataDriftDetector":
        if not reference_data:
            raise ValueError("reference_data must contain at least one feature.")
        self._reference = {
            name: [float(v) for v in vals] for name, vals in reference_data.items()
        }
        return self

    def detect(
        self,
        current_data: Mapping[str, Sequence[float]],
        features: Optional[Sequence[str]] = None,
    ) -> DriftReport:
        if not self._reference:
            raise RuntimeError("DataDriftDetector must be fitted before detect().")
        target_features = list(features) if features is not None else list(self._reference)
        results: Dict[str, FeatureDriftResult] = {}

        for feat in target_features:
            if feat not in self._reference or feat not in current_data:
                raise KeyError(f"Feature {feat!r} missing from reference or current data.")
            ref_vals = self._reference[feat]
            cur_vals = [float(v) for v in current_data[feat]]
            psi_val = population_stability_index(ref_vals, cur_vals, n_bins=self.n_bins)
            ks_stat, ks_p = ks_two_sample(ref_vals, cur_vals)
            js_val = jensen_shannon_divergence(ref_vals, cur_vals, n_bins=self.n_bins)
            w_val = wasserstein_1d(ref_vals, cur_vals)

            if psi_val >= self.psi_severe or js_val >= self.js_threshold * 2.0:
                severity = "severe"
            elif psi_val >= self.psi_moderate or ks_p < self.ks_alpha or js_val >= self.js_threshold:
                severity = "moderate"
            else:
                severity = "none"

            results[feat] = FeatureDriftResult(
                feature=feat,
                psi=psi_val,
                ks_statistic=ks_stat,
                ks_p_value=ks_p,
                js_divergence=js_val,
                wasserstein=w_val,
                severity=severity,
                drifted=severity != "none",
            )

        n_drifted = sum(1 for r in results.values() if r.drifted)
        share = n_drifted / len(results) if results else 0.0
        return DriftReport(
            n_features=len(results),
            n_drifted=n_drifted,
            drift_share=share,
            dataset_drifted=share >= self.dataset_drift_share,
            features=results,
        )
