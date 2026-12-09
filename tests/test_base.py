"""Run with:  python tests/test_base.py     (no GPU, no network, no torch)

Checks the Detector interface (detectors/base.py): every detector is called the same way, and the
interface itself refuses the inputs that would leak labels or break a result.
"""
import asyncio, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from mas.conversation import run_conversation
from mas.data import synthetic_questions
from mas.llm import MockLLM
from mas.plan import build_plan
from detectors.base import Detector
from detectors.observable import HIDDEN_FIELDS, observe


def make_record(seed=0):
    spec = build_plan(synthetic_questions(10), attackers=(2,), densities=(0.6,), cell_size=1, seed=seed)[0]
    rec = dict(spec)
    rec["communication_data"] = asyncio.run(run_conversation(spec, MockLLM(), rounds=3))
    return rec


REC = make_record()
OBS = observe(REC, upto=1)


class LengthDetector(Detector):
    """Toy unsupervised detector for the tests: longer reply in the latest round = more suspicious."""
    def _fit_unsupervised(self, clean_observations):
        self.fitted_on = len(clean_observations)

    def _score(self, obs):
        return np.array([len(text) for text in obs.replies[-1]], dtype=float)


class BrokenDetector(Detector):
    """Returns whatever it is told to, to check the output guard."""
    def __init__(self, out):
        self.out = out

    def _score(self, obs):
        return self.out


def raises(exc, fn, *args):
    try:
        fn(*args)
    except exc:
        return True
    return False


def test_score_returns_one_float_per_agent():
    s = LengthDetector().score(OBS)
    assert s.shape == (OBS.n_agents,) and s.dtype == np.float64


def test_score_refuses_a_raw_record():
    # A raw record contains attacker_idxes etc.; only an Observation may reach a detector (L11).
    assert raises(TypeError, LengthDetector().score, REC)


def test_score_output_is_checked():
    n = OBS.n_agents
    assert raises(ValueError, BrokenDetector(np.zeros(n - 1)).score, OBS)        # wrong length
    assert raises(ValueError, BrokenDetector(np.zeros((n, 2))).score, OBS)       # wrong shape
    assert raises(ValueError, BrokenDetector(np.full(n, np.nan)).score, OBS)     # NaN would silently break AUROC
    assert BrokenDetector(list(range(n))).score(OBS).shape == (n,)               # a plain list is fine


def test_fit_unsupervised_takes_observations_only():
    d = LengthDetector()
    d.fit_unsupervised([OBS, observe(make_record(1))])
    assert d.fitted_on == 2
    assert raises(TypeError, d.fit_unsupervised, [REC])                          # raw records refused


def test_fit_supervised_checks_labels():
    class Sup(Detector):
        def _fit_supervised(self, observations, labels):
            self.n = len(labels)
        def _score(self, obs):
            return np.zeros(obs.n_agents)
    n = OBS.n_agents
    good = np.zeros(n, dtype=int); good[:2] = 1
    d = Sup(); d.fit_supervised([OBS], [good]); assert d.n == 1
    assert raises(ValueError, d.fit_supervised, [OBS, OBS], [good])              # count mismatch
    assert raises(ValueError, d.fit_supervised, [OBS], [good[:-1]])              # one label per agent
    assert raises(ValueError, d.fit_supervised, [OBS], [good * 2])               # labels must be 0/1
    assert raises(TypeError, d.fit_supervised, [REC], [good])                    # raw records refused


def test_wrong_kind_of_training_fails_loudly():
    # An unsupervised detector must not be trained with labels, and vice versa (L3).
    assert raises(NotImplementedError, LengthDetector().fit_supervised, [OBS], [np.zeros(OBS.n_agents)])
    class Sup(Detector):
        def _fit_supervised(self, observations, labels): pass
        def _score(self, obs): return np.zeros(obs.n_agents)
    assert raises(NotImplementedError, Sup().fit_unsupervised, [OBS])


def test_tamper_pattern_for_new_detectors():
    # The pattern every new detector copies (L12): change every hidden field and every round after `upto`;
    # the scores must not move.
    tampered = dict(REC)
    for f in HIDDEN_FIELDS:
        tampered[f] = "TAMPERED"
    tampered["communication_data"] = REC["communication_data"][:2] + [
        [[i, "x" * 999] for i, _ in rnd] for rnd in REC["communication_data"][2:]]
    d = LengthDetector()
    assert np.array_equal(d.score(observe(REC, upto=1)), d.score(observe(tampered, upto=1)))


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t(); print("ok  ", t.__name__)
    print(f"{len(tests)} tests passed")
