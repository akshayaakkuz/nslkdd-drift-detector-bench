import numpy as np
import pytest

from driftbench.detectors import DDM, DETECTORS, EDDM, PageHinkley


def bernoulli(p, n, seed):
    return (np.random.default_rng(seed).random(n) < p).astype(int)


def first_alarm(detector, errors):
    for i, err in enumerate(errors):
        if detector.update(int(err)):
            return i
    return None


def test_page_hinkley_silent_on_stationary_stream():
    assert first_alarm(PageHinkley(), bernoulli(0.10, 5000, seed=1)) is None


def test_ddm_false_alarms_are_rare_on_stationary_stream():
    # DDM can fire shortly after a reset when its reference point comes from
    # a lucky run of few errors; this bounds how often that happens.
    total = 0
    for seed in range(10):
        detector = DDM()
        total += sum(detector.update(int(e)) for e in bernoulli(0.10, 20000, seed))
    assert total / 10 < 3


@pytest.mark.parametrize("cls", [DDM, EDDM, PageHinkley])
def test_alarm_after_error_rate_jump(cls):
    errors = np.concatenate([bernoulli(0.05, 3000, 2), bernoulli(0.40, 2000, 3)])
    detector = cls()
    alarms = [i for i, e in enumerate(errors) if detector.update(int(e))]
    after = [a for a in alarms if a >= 3000]
    assert after, "detector never fired after the change"
    assert after[0] - 3000 < 1000


@pytest.mark.parametrize("cls", [DDM, EDDM, PageHinkley])
def test_no_alarm_when_model_is_perfect(cls):
    assert first_alarm(cls(), np.zeros(2000, dtype=int)) is None


@pytest.mark.parametrize("cls", [DDM, EDDM, PageHinkley])
def test_no_alarm_during_minimum_sample_period(cls):
    assert first_alarm(cls(), np.ones(25, dtype=int)) is None


def test_detector_resets_after_alarm():
    detector = DDM()
    errors = np.concatenate([bernoulli(0.05, 2000, 4), bernoulli(0.5, 500, 5)])
    assert first_alarm(detector, errors) is not None
    assert detector.n == 0 and detector.p_min == float("inf")


def test_registry_names():
    assert set(DETECTORS) == {"ddm", "eddm", "page_hinkley"}
