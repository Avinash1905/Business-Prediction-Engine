"""Distribution shape diagnostic computing moments, skewness, and excess kurtosis."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Mapping, Sequence


@dataclass(frozen=True)
class DistributionShape:
    """Shape statistics and transform hint for a single numeric feature."""

    feature: str
    count: int
    mean: float
    std: float
    skewness: float
    excess_kurtosis: float
    jarque_bera_stat: float
    shape_label: str
    recommended_transform: str


def _compute_moments(values: Sequence[float]) -> tuple[float, float, float, float]:
    """Return (mean, std, skewness, excess_kurtosis) for numeric sequence."""
    n = len(values)
    mean = sum(values) / n
    centered = [v - mean for v in values]
    m2 = sum(c * c for c in centered) / n
    std = math.sqrt(m2)
    if std < 1e-12:
        return mean, 0.0, 0.0, 0.0
    m3 = sum(c**3 for c in centered) / n
    m4 = sum(c**4 for c in centered) / n
    skew = m3 / (std**3)
    ex_kurt = (m4 / (std**4)) - 3.0
    return mean, std, skew, ex_kurt


def _classify_shape(skew: float, ex_kurt: float) -> str:
    """Assign human-readable shape label from skewness and excess kurtosis."""
    if abs(skew) >= 1.5:
        return "strongly_right_skewed" if skew > 0 else "strongly_left_skewed"
    if abs(skew) >= 0.75:
        return "moderately_right_skewed" if skew > 0 else "moderately_left_skewed"
    if ex_kurt >= 2.0:
        return "heavy_tailed"
    if ex_kurt <= -1.2:
        return "light_tailed"
    return "approx_symmetric"


def _suggest_transform(values: Sequence[float], skew: float, ex_kurt: float) -> str:
    """Recommend variance/skewness-stabilizing transform when warranted."""
    min_val = min(values)
    if abs(skew) >= 1.5:
        if min_val >= 0.0:
            return "log1p" if skew > 0 else "square"
        return "yeo_johnson"
    if abs(skew) >= 0.75 and min_val > 0.0:
        return "sqrt" if skew > 0 else "none"
    if ex_kurt >= 3.0:
        return "winsorize"
    return "none"


def profile_feature_shape(feature: str, values: Sequence[float]) -> DistributionShape:
    """Compute skewness, excess kurtosis, Jarque-Bera statistic, and transform advice."""
    clean = [float(v) for v in values if math.isfinite(float(v))]
    n = len(clean)
    if n < 4:
        return DistributionShape(
            feature=feature,
            count=n,
            mean=round(sum(clean) / n, 4) if n else 0.0,
            std=0.0,
            skewness=0.0,
            excess_kurtosis=0.0,
            jarque_bera_stat=0.0,
            shape_label="insufficient_data",
            recommended_transform="none",
        )

    mean, std, skew, ex_kurt = _compute_moments(clean)
    jb = (n / 6.0) * (skew * skew + (ex_kurt * ex_kurt) / 4.0)
    label = _classify_shape(skew, ex_kurt)
    transform = _suggest_transform(clean, skew, ex_kurt)

    return DistributionShape(
        feature=feature,
        count=n,
        mean=round(mean, 4),
        std=round(std, 4),
        skewness=round(skew, 4),
        excess_kurtosis=round(ex_kurt, 4),
        jarque_bera_stat=round(jb, 4),
        shape_label=label,
        recommended_transform=transform,
    )


def profile_dataset_shapes(features: Mapping[str, Sequence[float]]) -> List[DistributionShape]:
    """Profile all numeric feature columns sorted by absolute skewness descending."""
    profiles = [profile_feature_shape(name, features[name]) for name in sorted(features)]
    profiles.sort(key=lambda item: abs(item.skewness), reverse=True)
    return profiles
