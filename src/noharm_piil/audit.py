"""Certified replacement of a reference field by a candidate, using few sensors.

Target: D = mean_i (c_i - u_i)^2 - mean_i (b_i - u_i)^2 over the eligible points,
for candidate c, reference b and unknown truth u. A reading at point i returns
y_i = u_i + noise with zero-mean noise, |noise| <= noise_bound.

Two facts drive the design.
1. (c-y)^2 - (b-y)^2 has expectation (c-u)^2 - (b-u)^2: the noise variance
   cancels, so noisy sensors give an unbiased comparison.
2. The difference equals d*(c+b-2y) with d = c-b, which is zero wherever the two
   fields agree and is known everywhere before any audit sensor is read. So
   sensors are placed with probability proportional to |d_i| * h_i, where h_i
   bounds |c_i+b_i-2y|, and each draw is importance weighted.

The null H0: D >= eps is rejected by a betting test that is valid at every
stopping time. No assumption on the PDE, the training data or how c was built.
"""
from dataclasses import dataclass, asdict
import numpy as np
from .certify import BoundedBet


@dataclass
class Certificate:
    accepted: bool
    p_value: float
    reads: int
    estimate: float          # running mean; optional stopping can bias it
    identical: bool
    epsilon: float
    alpha: float
    design: str

    def to_dict(self):
        return asdict(self)


def certify_field(candidate, reference, read_sensor, *, bounds, noise_bound=0.0,
                  eligible=None, epsilon=0.0, alpha=.05, max_reads=2000,
                  design='targeted', seed=0, rng=None):
    """Certify the clipped candidate; exact equality is safe for epsilon >= 0.

    Nonidentical fields test the strict alternative Delta < epsilon.

    candidate, reference : arrays of equal shape (any dimension; stack complex
        fields as two real channels).
    read_sensor(i) : reading at flat index i. Each call must be an independent
        measurement. Indices are drawn here; choosing them yourself voids the test.
    bounds : (low, high) a-priori range of the true field.
    eligible : boolean mask of points the claim is about (e.g. exclude sensors
        already used to build the fields).
    """
    c0, b0 = np.asarray(candidate, float), np.asarray(reference, float)
    if c0.shape != b0.shape:
        raise ValueError("aligned fields required")
    c, b = c0.ravel(), b0.ravel()
    lo, hi = bounds
    if c.shape != b.shape or not np.isfinite(c).all() or not np.isfinite(b).all():
        raise ValueError('finite fields of equal shape required')
    if not np.isfinite([lo, hi, noise_bound, epsilon, alpha]).all() or not hi > lo or noise_bound < 0 or not 0 < alpha < 1 or max_reads < 0 or int(max_reads) != max_reads or design not in ('targeted', 'uniform'):
        raise ValueError('invalid contract')
    # Clipping into the declared range never increases squared error.
    c, b = np.clip(c, lo, hi), np.clip(b, lo, hi)
    if eligible is not None and (np.shape(eligible) != c0.shape or np.asarray(eligible).dtype != bool):
        raise ValueError("aligned boolean eligibility mask required")
    where = np.arange(c.size) if eligible is None else np.flatnonzero(np.ravel(eligible))
    if not where.size:
        raise ValueError('no eligible points')
    N = where.size
    c, b = c[where], b[where]
    d = c - b
    y_lo, y_hi = lo - noise_bound, hi + noise_bound
    mid = (c + b) / 2
    h = 2 * np.maximum(mid - y_lo, y_hi - mid)
    weight = np.abs(d) * h
    total = weight.sum()
    if total == 0:
        return Certificate(epsilon >= 0, 0.0 if epsilon >= 0 else 1.0, 0, 0.0, True, epsilon, alpha, design)
    if design == 'targeted':
        q = weight / total
    elif design == 'uniform':
        q = np.full(N, 1.0 / N)
    else:
        raise ValueError('design must be targeted or uniform')
    scale = np.divide(1.0, N * q, out=np.zeros(N), where=q > 0)
    # Two e-processes on the same draws; their average is again an e-process.
    plain = float(np.max(np.abs(d) * h * scale))
    offset = -float(np.mean(d ** 2))                      # known exactly
    reach = np.maximum(c - y_lo, y_hi - c)
    control = abs(offset) + float(np.max(2 * np.abs(d) * reach * scale))
    bets = [BoundedBet(plain, epsilon), BoundedBet(control, epsilon)]
    rng = np.random.default_rng(seed) if rng is None else rng
    draws = rng.choice(N, size=int(max_reads), p=q)
    running, p, reads, best = 0.0, 1.0, 0, 0.0
    impossible = any(bet.p_value == 0 for bet in bets)    # epsilon exceeds every value
    if impossible:
        p = 0.0
    for k in draws:
        if p <= alpha:
            break
        y = float(read_sensor(int(where[k])))
        if not y_lo - 1e-9 <= y <= y_hi + 1e-9:
            raise ValueError(f'reading {y} outside declared range [{y_lo}, {y_hi}]: certificate void')
        z1 = scale[k] * d[k] * (c[k] + b[k] - 2 * y)
        z2 = offset - 2 * scale[k] * d[k] * (y - c[k])
        for bet, z in zip(bets, (z1, z2)):
            bet.update(z)
        reads += 1
        running += z1
        # Average the CURRENT wealth of the two processes, then take the running
        # maximum of that average (Ville). Averaging two maxima would be invalid.
        best = max(best, float(np.mean([bet.wealth.mean() for bet in bets])))
        p = min(1.0, 1.0 / best) if best > 0 else 1.0
    return Certificate(bool(p <= alpha), float(p), reads, running / max(reads, 1), False,
                       epsilon, alpha, design)


def planned_draws(candidate, reference, *, bounds, noise_bound=0.0, eligible=None,
                  max_reads=2000, design='targeted', seed=0):
    """The sensor locations certify_field will ask for, in order."""
    asked = []

    def record(i):
        asked.append(i)
        lo, hi = bounds
        return (lo + hi) / 2            # placeholder; only the order is used

    certify_field(candidate, reference, record, bounds=bounds, noise_bound=noise_bound,
                  eligible=eligible, max_reads=max_reads, design=design, seed=seed,
                  alpha=1e-300, epsilon=-1e30)     # never rejects, so every draw is listed
    return asked


def certify_holdout(candidate, reference, readings, *, bounds, noise_bound=0.0,
                    max_change, epsilon=0.0, alpha=.05, seed=0):
    """For held-out readings you ALREADY have at random locations.

    candidate, reference, readings are aligned 1-D arrays at the held-out points.
    The claim is about the distribution the locations were drawn from, so they
    must be i.i.d. random draws from it (not hand-picked). max_change, fixed in
    advance, limits |candidate-reference|; the certified object is the candidate
    clipped to reference +/- max_change.
    """
    lo, hi = bounds
    if not np.isfinite([lo, hi, noise_bound, max_change, epsilon, alpha]).all() or hi <= lo or noise_bound < 0 or max_change < 0 or not 0 < alpha < 1:
        raise ValueError("invalid holdout contract")
    if not all(np.isfinite(np.asarray(z, float)).all() for z in (candidate, reference, readings)):
        raise ValueError("finite holdout data required")
    b = np.clip(np.asarray(reference, float), lo, hi)
    c = np.clip(np.clip(np.asarray(candidate, float), b - max_change, b + max_change), lo, hi)
    y = np.asarray(readings, float)
    if not (c.shape == b.shape == y.shape) or c.ndim != 1 or not y.size:
        raise ValueError('aligned non-empty 1-D arrays required')
    if y.min() < lo - noise_bound - 1e-9 or y.max() > hi + noise_bound + 1e-9:
        raise ValueError('readings outside declared range: certificate void')
    z = (c - y) ** 2 - (b - y) ** 2
    bound = max_change * 2 * (hi - lo + noise_bound)
    bet = BoundedBet(bound, epsilon)
    p, used = bet.p_value, 0
    for k in np.random.default_rng(seed).permutation(len(z)):
        if p <= alpha:
            break
        p = bet.update(z[k])
        used += 1
    return Certificate(bool(p <= alpha), float(p), used, float(z.mean()), bool(np.all(c == b)),
                       epsilon, alpha, 'holdout')


def certified_mosaic(candidate, reference, read_sensor, regions, *, alpha=.05, **kw):
    """Accept the candidate region by region; keep the reference elsewhere.

    regions is an integer label array of the field's shape, fixed beforehand.
    With probability at least 1-alpha no accepted region is worse than the
    reference, hence the mosaic is no worse than the reference overall.
    """
    regions = np.asarray(regions)
    if regions.shape != np.shape(reference) or regions.shape != np.shape(candidate):
        raise ValueError("aligned region and field shapes required")
    eligible = np.ones(regions.shape, bool) if kw.get("eligible") is None else np.asarray(kw["eligible"])
    if eligible.shape != regions.shape or eligible.dtype != bool or not eligible.any():
        raise ValueError("aligned nonempty boolean eligibility mask required")
    if kw.get("epsilon", 0.) > 0 or not 0 < alpha < 1:
        raise ValueError("mosaic requires a nonpositive margin and valid alpha")
    labels = np.unique(regions[eligible])
    out = np.array(reference, float, copy=True)
    lo, hi = kw['bounds']
    out[eligible] = np.clip(out[eligible], lo, hi)
    certs = {}
    seed = kw.pop('seed', 0)
    for n, g in enumerate(labels):
        mask = regions == g
        if 'eligible' in kw and kw['eligible'] is not None:
            use = mask & np.asarray(kw['eligible'], bool)
        else:
            use = mask
        options = {k: v for k, v in kw.items() if k != 'eligible'}
        cert = certify_field(candidate, reference, read_sensor, eligible=use,
                             alpha=alpha / len(labels), seed=seed + n, **options)
        certs[int(g)] = cert
        if cert.accepted:
            out[use] = np.clip(np.asarray(candidate, float), lo, hi)[use]
    return out, certs


def select_and_certify(candidates, reference, read_sensor, *, alpha=.05, seed=0, **kw):
    """Test each of K pre-specified candidates at alpha/K; return the best certified."""
    certs = {name: certify_field(field, reference, read_sensor, alpha=alpha / len(candidates),
                                 seed=seed + n, **kw)
             for n, (name, field) in enumerate(candidates.items())}
    passed = [n for n, c in certs.items() if c.accepted]
    best = min(passed, key=lambda n: certs[n].estimate) if passed else None
    return best, certs


def true_difference(candidate, reference, truth, bounds, eligible=None):
    """Ground-truth D, for evaluation only."""
    lo, hi = bounds
    c, b, u = (np.clip(np.asarray(v, float), lo, hi).ravel() for v in (candidate, reference, truth))
    m = slice(None) if eligible is None else np.ravel(eligible)
    return float(np.mean((c[m] - u[m]) ** 2) - np.mean((b[m] - u[m]) ** 2))
