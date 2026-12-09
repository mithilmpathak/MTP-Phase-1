"""Run with:  python tests/test_selection.py     (no GPU, no network, no torch)

Checks detectors/selection.py on small examples that can be verified by hand.
"""
import pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from detectors.selection import calibrate_threshold, oracle_topk, threshold


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_oracle_topk_picks_the_k_highest():
    assert oracle_topk([0.1, 0.9, 0.5, 0.8], 2) == [1, 3]
    assert oracle_topk([0.1, 0.9, 0.5, 0.8], 0) == []
    assert oracle_topk([0.1, 0.9, 0.5, 0.8], 4) == [0, 1, 2, 3]
    assert raises(ValueError, oracle_topk, [0.1, 0.9], 3)


def test_oracle_topk_ties_go_to_the_lower_index():
    # Deterministic tie-breaking, so a defended run is reproducible.
    assert oracle_topk([1.0, 1.0, 1.0], 1) == [0]
    assert oracle_topk([0.0, 2.0, 2.0, 2.0], 2) == [1, 2]


def test_threshold_is_strict():
    assert threshold([0.1, 0.5, 0.7], 0.5) == [2]           # equal to tau is NOT flagged
    assert threshold([0.1, 0.5, 0.7], 1.0) == []
    assert threshold([0.1, 0.5, 0.7], -np.inf) == [0, 1, 2]


def test_calibrate_hand_example():
    clean = [np.arange(1, 6), np.arange(6, 11)]             # two clean conversations, scores 1..10 overall
    # 10 clean agents, target FPR 0.2 -> at most 2 may be flagged -> tau = 8 flags only 9 and 10
    assert calibrate_threshold(clean, 0.2) == 8
    assert calibrate_threshold(clean, 0.25) == 8            # 2.5 allowed -> still 2 (never above the target)
    assert calibrate_threshold(clean, 0.0) == 10            # nothing clean may be flagged


def test_calibrated_fpr_never_exceeds_target():
    rng = np.random.default_rng(0)
    clean = [rng.normal(size=8) for _ in range(50)]          # 400 clean agents
    pooled = np.concatenate(clean)
    for fpr in (0.0, 0.01, 0.05, 0.1, 0.29, 0.5):
        tau = calibrate_threshold(clean, fpr)
        achieved = np.mean(pooled > tau)
        assert achieved <= fpr, (fpr, achieved)
        assert achieved >= fpr - 1 / len(pooled), (fpr, achieved)   # and it is as close to the target as possible


def test_calibrate_with_ties_stays_conservative():
    # All clean scores equal: any tau below them would flag everyone, so none may be flagged.
    tau = calibrate_threshold([np.ones(4)], 0.5)
    assert threshold(np.ones(4), tau) == []


def test_calibrate_rejects_bad_inputs():
    assert raises(ValueError, calibrate_threshold, [], 0.1)
    assert raises(ValueError, calibrate_threshold, [np.ones(3)], 1.0)
    assert raises(ValueError, calibrate_threshold, [np.ones(3)], -0.1)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
