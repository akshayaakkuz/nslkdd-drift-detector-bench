import numpy as np
import pytest

from driftbench.stream import run_stream


def synthetic_stream(n_before=4000, n_after=4000, seed=0):
    """Two Gaussian classes; after the change point the labels are swapped."""
    rng = np.random.default_rng(seed)
    n = n_before + n_after
    y = rng.integers(0, 2, n)
    x = rng.normal(size=(n, 5)) + 3.0 * y[:, None]
    y[n_before:] = 1 - y[n_before:]
    return x, y, n_before


@pytest.mark.parametrize("strategy", ["ddm", "eddm", "page_hinkley"])
def test_detector_strategy_recovers_from_drift(strategy):
    x, y, cp = synthetic_stream()
    kwargs = dict(warmup=1000, retrain_size=300)
    static = run_stream(x, y, "static", **kwargs).summary(1000, cp)
    adaptive = run_stream(x, y, strategy, **kwargs).summary(1000, cp)
    assert static["accuracy_before"] > 0.95
    assert static["accuracy_after"] < 0.10
    assert adaptive["detection_delay"] is not None
    assert adaptive["detection_delay"] < 300
    assert adaptive["accuracy_after"] > 0.80


def test_static_never_updates_and_continual_always_does():
    x, y, cp = synthetic_stream()
    static = run_stream(x, y, "static", warmup=1000)
    continual = run_stream(x, y, "continual", warmup=1000)
    assert static.model_updates == 0 and not static.alarms
    assert continual.model_updates == len(y) - 1000
    assert len(static.errors) == len(y) - 1000


def test_runs_are_deterministic():
    x, y, _ = synthetic_stream()
    a = run_stream(x, y, "ddm", warmup=1000, seed=3)
    b = run_stream(x, y, "ddm", warmup=1000, seed=3)
    assert a.alarms == b.alarms and (a.errors == b.errors).all()


def test_invalid_inputs():
    x, y, _ = synthetic_stream()
    with pytest.raises(ValueError):
        run_stream(x, y, "nope")
    with pytest.raises(ValueError):
        run_stream(x[:100], y[:100], "static", warmup=1000)
