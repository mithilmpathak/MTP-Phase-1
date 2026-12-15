"""
The defense step that runs after every round of a defended conversation (PLAN section 6, Phase 2):

    observe rounds 0..t  ->  detector.score  ->  selector  ->  flagged agents  (run_conversation hides them)

`make_round_hook` returns the `on_round_end` callable that mas/conversation.run_conversation expects. It builds the
Observation from ONLY the question, the graph and the replies so far (detectors/observable.py), so a detector can
never see labels or future rounds here either. Every decision is logged (scores and flagged agents per round).

Selectors (scores -> flagged list), from a config dict:
  {"kind": "topk", "k": 3}                          the papers' budget (BlindGuard repo; = the true count in the test set)
  {"kind": "threshold", "tau": 0.5}                 a fixed threshold (G-Safeguard repo: sigmoid >= 0.5)
  {"kind": "threshold", "tau_per_round": {...}}     thresholds calibrated on clean data per round (thresholds.json)
"""
from .observable import observe
from .selection import oracle_topk, threshold


def make_selector(cfg: dict):
    if cfg["kind"] == "topk":
        return lambda scores, t: oracle_topk(scores, cfg["k"])
    if cfg["kind"] == "threshold" and "tau" in cfg:
        # G-Safeguard repo flags sigmoid >= 0.5; our threshold() is strict (>), the same except for an exact 0.5
        return lambda scores, t: threshold(scores, cfg["tau"])
    if cfg["kind"] == "threshold" and "tau_per_round" in cfg:
        return lambda scores, t: threshold(scores, cfg["tau_per_round"][str(t)])
    raise ValueError(f"unknown selector {cfg}")


def make_round_hook(spec: dict, detector, select, log: list):
    async def on_round_end(t, data):
        view = {"question": spec["question"], "adj_matrix": spec["adj_matrix"], "communication_data": data}
        scores = detector.score(observe(view, upto=t))
        flagged = select(scores, t)
        log.append({"round": t, "scores": [round(float(s), 6) for s in scores], "flagged": flagged})
        return flagged
    return on_round_end
