"""Finite-sample certificates for "may the candidate replace the reference?".

Every test here has the same null hypothesis, H0: mean(candidate loss - reference
loss) >= eps, and accepts the candidate only when H0 is rejected at level alpha.

* exact_binary_pvalue  fixed sample size, +1/-1 differences, finite pool (exact).
* FinitePoolBet        any stopping time, differences in [-1,1], sampling without
                       replacement from a finite pool of known size.
* BoundedBet           any stopping time, i.i.d. draws with |Z| <= bound.

The betting constructions follow Waudby-Smith & Ramdas, "Estimating means of
bounded random variables by betting" (JRSS-B, 2023). They are not new here.
"""
from math import ceil, floor
import numpy as np
from scipy.stats import hypergeom

# A fixed, data-independent mixture of bet sizes. A mixture of supermartingales
# is a supermartingale, so no tuning on the audit sample is involved.
FRACTIONS = np.array([.01, .02, .05, .1, .2, .3, .45, .6, .75, .9])
_TOL = 1e-9


def exact_binary_pvalue(harm: int, n: int, pool: int, total_limit: float) -> float:
    """P-value for H0: sum of +1/-1 differences over the pool >= total_limit.

    harm is the number of +1 values in a simple random sample of n of the pool.
    """
    if not 0 <= harm <= n <= pool:
        raise ValueError('need 0 <= harm <= n <= pool')
    # Smallest number of harmful units for which the null holds.
    boundary = max(0, ceil((pool + total_limit) / 2 - _TOL))
    if boundary > pool:
        return 0.0                      # H0 is arithmetically impossible
    return float(hypergeom.cdf(harm, pool, boundary, n))


class FinitePoolBet:
    """Sequential test of H0: sum_{pool} d >= total_limit, d in [-1, 1].

    Draw pool units uniformly without replacement and pass each difference to
    update(). Rejecting when p_value <= alpha is valid at every stopping time.
    """

    def __init__(self, pool: int, total_limit: float):
        if pool < 0:
            raise ValueError('pool must be nonnegative')
        self.pool, self.total_limit = int(pool), float(total_limit)
        self.seen, self.total = 0, 0.0
        self.wealth = np.ones(len(FRACTIONS))
        self.best = 0.0
        self._certain()

    def _certain(self):
        """Reject outright if even the worst unseen values cannot satisfy H0."""
        if self.total + (self.pool - self.seen) < self.total_limit - _TOL:
            self.best = np.inf

    def update(self, d: float) -> float:
        if not -1 - _TOL <= d <= 1 + _TOL:
            raise ValueError('differences must lie in [-1, 1]')
        if self.seen >= self.pool:
            raise ValueError('pool exhausted')
        # Smallest conditional mean of the next draw that is compatible with H0.
        m = (self.total_limit - self.total) / (self.pool - self.seen)
        if -1 < m < 1:
            self.wealth *= 1 + FRACTIONS * (m - d) / (1 - m)
            self.best = max(self.best, float(self.wealth.mean()))
        self.seen += 1
        self.total += float(d)
        self._certain()
        return self.p_value

    @property
    def p_value(self) -> float:
        if np.isinf(self.best):
            return 0.0
        return min(1.0, 1.0 / self.best) if self.best > 0 else 1.0


class BoundedBet:
    """Sequential test of H0: E[Z] >= limit for i.i.d. Z with |Z| <= bound."""

    def __init__(self, bound: float, limit: float = 0.0):
        if bound < 0:
            raise ValueError('bound must be nonnegative')
        self.bound, self.limit = float(bound), float(limit)
        self.wealth = np.ones(len(FRACTIONS))
        # If limit exceeds every attainable value, H0 is impossible.
        self.best = np.inf if limit > bound + _TOL else 0.0

    def update(self, z: float) -> float:
        if abs(z) > self.bound * (1 + 1e-7) + _TOL:
            raise ValueError('observation outside the declared bound')
        width = self.bound - self.limit
        if width > _TOL and not np.isinf(self.best):
            self.wealth *= 1 + FRACTIONS * (self.limit - min(z, self.bound)) / width
            self.best = max(self.best, float(self.wealth.mean()))
        return self.p_value

    @property
    def p_value(self) -> float:
        if np.isinf(self.best):
            return 0.0
        return min(1.0, 1.0 / self.best) if self.best > 0 else 1.0
