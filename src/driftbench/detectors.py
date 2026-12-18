"""Error-rate drift detectors, implemented from the original papers.

Every detector consumes a stream of 0/1 prediction errors (1 = the model was
wrong) through ``update`` and returns True when it signals a drift. After a
signal the detector resets itself.

* DDM  - Gama et al., "Learning with Drift Detection", SBIA 2004.
* EDDM - Baena-Garcia et al., "Early Drift Detection Method", 2006.
* Page-Hinkley - Page, "Continuous Inspection Schemes", Biometrika 1954,
  in the form commonly used for data streams (Gama et al., 2013 survey).
"""

from __future__ import annotations

import math


class DDM:
    """Drift Detection Method: watches the error rate p and its std s.

    Signals when p + s > p_min + drift_level * s_min, where (p_min, s_min)
    is the best operating point seen since the last reset.
    """

    name = "ddm"

    def __init__(self, min_samples: int = 30, drift_level: float = 3.0) -> None:
        self.min_samples = min_samples
        self.drift_level = drift_level
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.p = 1.0
        self.s = 0.0
        self.p_min = math.inf
        self.s_min = math.inf

    def update(self, error: int) -> bool:
        self.n += 1
        self.p += (error - self.p) / self.n
        self.s = math.sqrt(self.p * (1.0 - self.p) / self.n)
        if self.n < self.min_samples or self.p == 0.0:
            # No error seen yet: s is 0 and gives no usable reference point.
            return False
        if self.p + self.s <= self.p_min + self.s_min:
            self.p_min, self.s_min = self.p, self.s
        if self.p + self.s > self.p_min + self.drift_level * self.s_min:
            self.reset()
            return True
        return False


class EDDM:
    """Early Drift Detection Method: watches the distance between errors.

    Tracks the mean m and std s of the number of samples between consecutive
    errors. Signals when (m + 2s) / (m_max + 2 s_max) drops below ``beta``.
    """

    name = "eddm"

    def __init__(self, min_errors: int = 30, beta: float = 0.90) -> None:
        self.min_errors = min_errors
        self.beta = beta
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.last_error_at = 0
        self.num_errors = 0
        self.mean = 0.0
        self.var_sum = 0.0
        self.best = 0.0

    def update(self, error: int) -> bool:
        self.n += 1
        if not error:
            return False
        distance = self.n - self.last_error_at
        self.last_error_at = self.n
        self.num_errors += 1
        old_mean = self.mean
        self.mean += (distance - old_mean) / self.num_errors
        self.var_sum += (distance - old_mean) * (distance - self.mean)
        std = math.sqrt(self.var_sum / self.num_errors)
        level = self.mean + 2.0 * std
        if self.num_errors < self.min_errors:
            return False
        if level > self.best:
            self.best = level
            return False
        if level / self.best < self.beta:
            self.reset()
            return True
        return False


class PageHinkley:
    """Page-Hinkley test for an increase in the mean error.

    Accumulates m_t = sum(x_i - mean_i - delta) and signals when
    m_t - min(m_t) exceeds ``threshold``.
    """

    name = "page_hinkley"

    def __init__(
        self, min_samples: int = 30, delta: float = 0.005, threshold: float = 50.0
    ) -> None:
        self.min_samples = min_samples
        self.delta = delta
        self.threshold = threshold
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.mean = 0.0
        self.cum = 0.0
        self.cum_min = 0.0

    def update(self, error: int) -> bool:
        self.n += 1
        self.mean += (error - self.mean) / self.n
        self.cum += error - self.mean - self.delta
        self.cum_min = min(self.cum_min, self.cum)
        if self.n < self.min_samples:
            return False
        if self.cum - self.cum_min > self.threshold:
            self.reset()
            return True
        return False


DETECTORS = {cls.name: cls for cls in (DDM, EDDM, PageHinkley)}
