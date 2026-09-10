"""Deterministic temporal-motif features for calibrated PRNU evidence.

The primary signal is expected to be a one-dimensional sequence of soft
evidence values in [0, 1].  A second, same-length sequence can be supplied for
the circular-shift coupling control (for example face motion or a challenge
trace).  The module deliberately contains no learned thresholds and no random
number generator: thresholds must be selected on development data.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


FEATURE_NAMES: tuple[str, ...] = (
    "adjacent_high_high_rate",
    "high_low_high_within_k_rate",
    "recovery_gap_mean_frames",
    "recovery_gap_variance_frames2",
    "soft_persistence",
    "shuffle_sensitive_order_statistic",
    "circular_shift_coupling_z",
)


def _one_dimensional_finite(values: Sequence[float] | np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional; got shape {array.shape}")
    if array.size == 0:
        raise ValueError(f"{name} must contain at least one value")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    return array


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a_centered = a - a.mean()
    b_centered = b - b.mean()
    denominator = float(np.linalg.norm(a_centered) * np.linalg.norm(b_centered))
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.dot(a_centered, b_centered) / denominator)


def _recovery_gaps(high: np.ndarray, low: np.ndarray, max_gap: int) -> tuple[int, np.ndarray]:
    """Return eligible high->low drops and their first high recovery gaps.

    A predeclared high-low-high motif starts with an adjacent high-to-low drop.
    It succeeds when the first subsequent high occurs one through ``max_gap``
    frames after the low.  Using the first recovery makes every drop one
    independent decision unit instead of counting many overlapping endpoints.
    """

    if high.size < 3:
        return 0, np.empty(0, dtype=np.float64)
    low_indices = np.flatnonzero(high[:-1] & low[1:]) + 1
    gaps: list[float] = []
    for low_index in low_indices:
        stop = min(high.size, low_index + max_gap + 1)
        recovered = np.flatnonzero(high[low_index + 1 : stop])
        if recovered.size:
            gaps.append(float(recovered[0] + 1))
    return int(low_indices.size), np.asarray(gaps, dtype=np.float64)


def _soft_persistence(evidence: np.ndarray) -> float:
    """Weighted analogue of P(high at t+1 | high at t)."""

    if evidence.size < 2:
        return 0.0
    denominator = float(evidence[:-1].sum())
    if denominator <= np.finfo(np.float64).eps:
        return 0.0
    return float(np.dot(evidence[:-1], evidence[1:]) / denominator)


def _shuffle_sensitive_order_statistic(evidence: np.ndarray) -> float:
    """Persistence relative to the exact random-order adjacency expectation.

    The observed mean absolute adjacent jump is compared with the expected
    jump under a uniformly random permutation of the same values.  Positive
    values indicate smoother/persistent ordering, values near zero are
    shuffle-like, and negative values indicate unusually alternating order.
    """

    n = evidence.size
    if n < 2:
        return 0.0
    observed_jump = float(np.mean(np.abs(np.diff(evidence))))
    # Exact Gini mean difference over distinct ordered pairs, computed in
    # O(n log n) rather than materializing an O(n^2) pairwise matrix.
    ordered = np.sort(evidence)
    coefficients = 2.0 * np.arange(n, dtype=np.float64) - n + 1.0
    unordered_pair_sum = float(np.dot(coefficients, ordered))
    random_order_jump = 2.0 * unordered_pair_sum / (n * (n - 1))
    if random_order_jump <= np.finfo(np.float64).eps:
        return 0.0
    return float(1.0 - observed_jump / random_order_jump)


def _circular_shift_coupling_z(
    evidence: np.ndarray,
    coupling: np.ndarray | None,
    minimum_shift: int,
) -> float:
    """Zero-lag correlation standardized by nonzero circular-shift controls."""

    n = evidence.size
    if coupling is None or n < 3:
        return 0.0
    eligible_shifts = [
        shift
        for shift in range(1, n)
        if min(shift, n - shift) >= minimum_shift
    ]
    if not eligible_shifts:
        return 0.0

    observed = _pearson(evidence, coupling)
    null = np.asarray(
        [_pearson(evidence, np.roll(coupling, shift)) for shift in eligible_shifts],
        dtype=np.float64,
    )
    spread = float(null.std(ddof=0))
    margin = float(observed - null.mean())
    if spread <= np.finfo(np.float64).eps:
        return margin
    return float(margin / spread)


def extract_temporal_transfer_features(
    evidence: Sequence[float] | np.ndarray,
    coupling: Sequence[float] | np.ndarray | None = None,
    *,
    high_threshold: float = 0.70,
    low_threshold: float = 0.30,
    max_gap: int = 5,
    minimum_circular_shift: int = 1,
) -> dict[str, float]:
    """Extract seven predeclared, order-aware temporal features.

    Parameters
    ----------
    evidence:
        Calibrated soft PRNU evidence in [0, 1].
    coupling:
        Optional same-length trace whose zero-lag alignment is tested against
        all eligible circular shifts.
    high_threshold, low_threshold:
        Development-frozen thresholds used for the hard motifs.  They must
        satisfy ``0 <= low_threshold < high_threshold <= 1``.
    max_gap:
        Maximum number of frames from a low state to its first high recovery.
    minimum_circular_shift:
        Circular distance around zero excluded from the coupling null.  Use a
        larger value to avoid treating near-zero autocorrelation as a null.
    """

    x = _one_dimensional_finite(evidence, "evidence")
    tolerance = 32 * np.finfo(np.float64).eps
    if np.any(x < -tolerance) or np.any(x > 1.0 + tolerance):
        raise ValueError("evidence values must lie in [0, 1]")
    x = np.clip(x, 0.0, 1.0)
    if not 0.0 <= low_threshold < high_threshold <= 1.0:
        raise ValueError("thresholds must satisfy 0 <= low < high <= 1")
    if isinstance(max_gap, bool) or int(max_gap) != max_gap or max_gap < 1:
        raise ValueError("max_gap must be a positive integer")
    if (
        isinstance(minimum_circular_shift, bool)
        or int(minimum_circular_shift) != minimum_circular_shift
        or minimum_circular_shift < 1
    ):
        raise ValueError("minimum_circular_shift must be a positive integer")
    max_gap = int(max_gap)
    minimum_circular_shift = int(minimum_circular_shift)

    y: np.ndarray | None = None
    if coupling is not None:
        y = _one_dimensional_finite(coupling, "coupling")
        if y.size != x.size:
            raise ValueError("coupling must have the same length as evidence")

    high = x >= high_threshold
    low = x <= low_threshold
    adjacent_rate = float(np.mean(high[:-1] & high[1:])) if x.size >= 2 else 0.0

    eligible_drops, recovery_gaps = _recovery_gaps(high, low, max_gap)
    recovery_rate = float(recovery_gaps.size / eligible_drops) if eligible_drops else 0.0
    gap_mean = float(recovery_gaps.mean()) if recovery_gaps.size else 0.0
    gap_variance = float(recovery_gaps.var(ddof=0)) if recovery_gaps.size else 0.0

    values = (
        adjacent_rate,
        recovery_rate,
        gap_mean,
        gap_variance,
        _soft_persistence(x),
        _shuffle_sensitive_order_statistic(x),
        _circular_shift_coupling_z(x, y, minimum_circular_shift),
    )
    return dict(zip(FEATURE_NAMES, map(float, values), strict=True))


def feature_vector(
    evidence: Sequence[float] | np.ndarray,
    coupling: Sequence[float] | np.ndarray | None = None,
    **kwargs: float | int,
) -> tuple[np.ndarray, tuple[str, ...]]:
    """Return the same features as a fixed-order NumPy vector and names."""

    features = extract_temporal_transfer_features(evidence, coupling, **kwargs)
    return np.asarray([features[name] for name in FEATURE_NAMES]), FEATURE_NAMES


def _self_test() -> None:
    evidence = np.asarray([0.90, 0.85, 0.10, 0.20, 0.80, 0.90, 0.10, 0.20, 0.85, 0.90])
    features = extract_temporal_transfer_features(
        evidence,
        evidence.copy(),
        high_threshold=0.75,
        low_threshold=0.25,
        max_gap=3,
        minimum_circular_shift=1,
    )
    assert tuple(features) == FEATURE_NAMES
    assert np.isclose(features["adjacent_high_high_rate"], 3.0 / 9.0)
    assert np.isclose(features["high_low_high_within_k_rate"], 1.0)
    assert np.isclose(features["recovery_gap_mean_frames"], 2.0)
    assert np.isclose(features["recovery_gap_variance_frames2"], 0.0)
    assert np.all(np.isfinite(list(features.values())))

    clustered = np.r_[np.zeros(6), np.ones(6)]
    alternating = np.tile([0.0, 1.0], 6)
    clustered_order = extract_temporal_transfer_features(clustered)[
        "shuffle_sensitive_order_statistic"
    ]
    alternating_order = extract_temporal_transfer_features(alternating)[
        "shuffle_sensitive_order_statistic"
    ]
    assert clustered_order > alternating_order

    phase = np.arange(17, dtype=np.float64)
    aligned = 0.5 + 0.45 * np.sin(2.0 * np.pi * phase / phase.size)
    coupling_z = extract_temporal_transfer_features(aligned, aligned)[
        "circular_shift_coupling_z"
    ]
    assert coupling_z > 1.0

    vector, names = feature_vector(evidence)
    assert names == FEATURE_NAMES and vector.shape == (len(FEATURE_NAMES),)
    print("temporal_transfer self-test: PASS")


if __name__ == "__main__":
    _self_test()
