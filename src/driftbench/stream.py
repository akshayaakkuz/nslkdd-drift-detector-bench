"""Prequential (test-then-train) evaluation of update strategies on a stream.

Strategies
----------
static      Train once on the warm-up window, never update.
continual   Update the model on every labelled batch (no detector).
<detector>  Keep the model frozen; when the detector signals drift, collect the
            next ``retrain_size`` labelled samples and refit from scratch on
            exactly those (data from before the alarm is discarded).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

from .detectors import DETECTORS

CLASSES = np.array([0, 1])


@dataclass
class RunResult:
    strategy: str
    errors: np.ndarray  # 0/1 per evaluated sample (after warm-up)
    alarms: list[int] = field(default_factory=list)  # absolute stream positions
    model_updates: int = 0  # labelled samples used for fitting after warm-up

    def summary(self, warmup: int, change_point: int | None) -> dict:
        out = {
            "strategy": self.strategy,
            "accuracy": 1.0 - float(self.errors.mean()),
            "alarms": len(self.alarms),
            "model_updates": self.model_updates,
        }
        if change_point is not None:
            split = change_point - warmup
            out["accuracy_before"] = 1.0 - float(self.errors[:split].mean())
            out["accuracy_after"] = 1.0 - float(self.errors[split:].mean())
            out["false_alarms"] = sum(a < change_point for a in self.alarms)
            after = [a for a in self.alarms if a >= change_point]
            out["detection_delay"] = after[0] - change_point if after else None
        return out


def _fit_window(x: np.ndarray, y: np.ndarray, seed: int, epochs: int = 5):
    """Fit scaler + linear model from scratch on one window."""
    scaler = StandardScaler().fit(x)
    model = SGDClassifier(loss="log_loss", alpha=1e-4, random_state=seed)
    rng = np.random.default_rng(seed)
    xs = scaler.transform(x)
    for _ in range(epochs):
        order = rng.permutation(len(y))
        model.partial_fit(xs[order], y[order], classes=CLASSES)
    return scaler, model


def run_stream(
    x: np.ndarray,
    y: np.ndarray,
    strategy: str,
    warmup: int = 5000,
    batch: int = 32,
    retrain_size: int = 2000,
    seed: int = 0,
) -> RunResult:
    if strategy not in ("static", "continual") and strategy not in DETECTORS:
        raise ValueError(f"unknown strategy: {strategy}")
    if len(y) <= warmup:
        raise ValueError("stream is shorter than the warm-up window")

    scaler, model = _fit_window(x[:warmup], y[:warmup], seed)
    detector = DETECTORS[strategy]() if strategy in DETECTORS else None
    errors = np.empty(len(y) - warmup, dtype=np.int8)
    result = RunResult(strategy=strategy, errors=errors)
    retrain_at: int | None = None
    alarm_at = 0

    for start in range(warmup, len(y), batch):
        stop = min(start + batch, len(y))
        xb, yb = x[start:stop], y[start:stop]
        wrong = (model.predict(scaler.transform(xb)) != yb).astype(np.int8)
        errors[start - warmup : stop - warmup] = wrong

        if strategy == "continual":
            model.partial_fit(scaler.transform(xb), yb)
            result.model_updates += len(yb)
        elif detector is not None:
            if retrain_at is None:
                for offset, err in enumerate(wrong):
                    if detector.update(int(err)):
                        result.alarms.append(start + offset)
                        alarm_at = start + offset
                        retrain_at = alarm_at + retrain_size
                        break
            if retrain_at is not None and stop >= min(retrain_at, len(y)):
                lo = alarm_at
                scaler, model = _fit_window(x[lo:stop], y[lo:stop], seed)
                result.model_updates += stop - lo
                detector.reset()
                retrain_at = None
    return result
