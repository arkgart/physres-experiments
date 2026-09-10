import math

import numpy as np

from power_simulation import apcer_threshold, auc_fast, boundary_ceiling, make_layout


def test_exact_layout_counts():
    one = make_layout(10, 1)
    two = make_layout(10, 2)
    assert one.rows == 2400
    assert two.rows == 4800
    assert int(one.label.sum()) == 1600
    assert int((one.label == 0).sum()) == 800
    for island in range(10):
        mask = one.island == island
        assert int(mask.sum()) == 240
        assert int(one.label[mask].sum()) == 160


def test_auc_and_threshold_numeric_conventions():
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    assert auc_fast(labels, np.asarray([0.0, 1.0, 2.0, 3.0])) == 1.0
    attack_labels = np.asarray([1] * 20 + [0], dtype=np.int8)
    scores = np.asarray(list(range(20)) + [-1], dtype=np.float64)
    threshold = apcer_threshold(attack_labels, scores, 0.05)
    assert threshold == 1.0
    assert np.mean(scores[:20] < threshold) == 0.05
    assert apcer_threshold(np.zeros(3, dtype=np.int8), np.arange(3.0)) == -math.inf


def test_boundary_point_gate_is_near_half():
    result = boundary_ceiling(20_000, 77)
    for scenario in result["simulations"].values():
        assert 0.48 <= scenario["point_gate"]["estimate"] <= 0.52
