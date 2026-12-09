"""
Turning a detector's scores into a set of flagged agents (PLAN.md section 7, rule L5).

A detector only scores (detectors/base.py): one number per agent, higher = more suspicious. Deciding WHO is
flagged is a separate step, done here, so all detectors are judged with the same decision rule:

  oracle_topk(scores, k)                 flag the k highest scores. k = the true number of attackers is what the
                                         papers do at test time (K=3); it uses information a real defender lacks,
                                         so it is reported separately, for comparability only.
  threshold(scores, tau)                 flag every agent with score > tau. No attacker count needed.
  calibrate_threshold(clean_scores, f)   choose tau on ATTACK-FREE conversations so that at most a fraction f of
                                         (all-innocent) agents would be flagged: the target false-positive rate.

All selectors return a sorted list of agent indices, which is what run_conversation's on_round_end expects.
Flags are made sticky by mas/conversation.py, not here.

Calibration data rules (enforced by the caller, not checkable here): the clean scores must come from the same
detector at the same round prefix t, on attack-free conversations that are NOT the test set, and, for an
unsupervised detector, not the conversations it was trained on (training scores are optimistically low).
"""
import math
import numpy as np


def oracle_topk(scores, k: int) -> list[int]:
    scores = np.asarray(scores, dtype=float)
    if not 0 <= k <= len(scores):
        raise ValueError(f"k={k} must be between 0 and the number of agents ({len(scores)})")
    # stable sort on -score: among equal scores the lower agent index wins, so runs are reproducible
    order = np.argsort(-scores, kind="stable")
    return sorted(int(i) for i in order[:k])


def threshold(scores, tau: float) -> list[int]:
    # strict ">" so that calibrate_threshold's guarantee holds even when scores tie with tau
    return [int(i) for i in np.flatnonzero(np.asarray(scores, dtype=float) > tau)]


def calibrate_threshold(clean_scores, target_fpr: float) -> float:
    """clean_scores: one score array per attack-free conversation (lengths may differ); every agent is innocent,
    so each flagged agent is a false positive. Returns the smallest tau among the clean scores whose
    false-positive rate (share of clean agents with score > tau) is <= target_fpr."""
    if not 0 <= target_fpr < 1:
        raise ValueError("target_fpr must be in [0, 1)")
    if len(clean_scores) == 0:
        raise ValueError("no clean scores to calibrate on")
    s = np.sort(np.concatenate([np.asarray(x, dtype=float) for x in clean_scores]))
    n = len(s)
    allowed = math.floor(target_fpr * n + 1e-9)   # false positives we may make; 1e-9 absorbs 0.29*100 = 28.999...
    # flag only scores strictly above the (allowed+1)-th largest clean score -> at most `allowed` false positives
    # (fewer if several clean scores tie with it: ties are never flagged, so the rate errs on the safe side)
    return float(s[n - allowed - 1])
