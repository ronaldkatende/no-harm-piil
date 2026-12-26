"""Stronger versions of the two simple rules, so the comparison is not one-sided.

mean rule : accept if the average paired difference is negative, with 200, 1000
            or 3000 readings, placed uniformly or by the same targeted design as
            the certificate.
residual  : data misfit + w * PDE residual (relative to the reference), over a
            wide range of w.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from noharm_piil.fields import load, SPECS
from noharm_piil.pinv import Physics, residual_rms

dec = pd.read_csv(ROOT / 'results' / 'pde_decisions.csv')
W = (0.0, .015, .15, 1.5, 15.0, np.inf)
rows, cache = [], {}
for k, r in enumerate(dec.itertuples()):
    if r.dataset not in cache:
        x, t, u = load(r.dataset)
        cache[r.dataset] = u, Physics(r.dataset, x, t, SPECS[r.dataset]['periodic'])
    u, P = cache[r.dataset]
    frac, noise = round(r.fraction * 100), round(r.noise * 100)
    z = np.load(ROOT / 'data_cache' / 'fits' / f'{r.dataset}_{frac:02d}_{noise:02d}_{r.seed}.npz', allow_pickle=True)
    meta, ref, obs = z['meta'][0], z['reference'], z['observed']
    lo, hi = SPECS[r.dataset]['bounds']
    c_raw = z[f'c_{r.candidate}']
    c, b = np.clip(c_raw, lo, hi).ravel(), np.clip(ref, lo, hi).ravel()
    flat, eta, sigma = u.ravel(), meta['eta'], meta['sigma']
    where = np.flatnonzero(np.broadcast_to(~obs, u.shape).ravel())
    d = c[where] - b[where]
    mid = (c[where] + b[where]) / 2
    h = 2 * np.maximum(mid - (lo - eta), (hi + eta) - mid)
    weight = np.abs(d) * h
    row = dict(harmful=r.harmful)
    for design, q in (('uniform', np.full(where.size, 1 / where.size)), ('targeted', weight / weight.sum())):
        for n in (200, 1000, 3000):
            rng = np.random.default_rng([k, n, len(design)])
            pick = rng.choice(where.size, n, p=q)
            i = where[pick]
            y = flat[i] + (np.clip(rng.normal(0, sigma, n), -eta, eta) if sigma else 0)
            diff = (c[i] - y) ** 2 - (b[i] - y) ** 2
            row[f'mean_{design}_{n}'] = bool(np.mean(diff / (where.size * q[pick])) < 0)
    idx = np.flatnonzero(obs.ravel())
    # Readings used to build the fields are not stored; regenerate the misfit
    # from the reference, which interpolates them exactly.
    vals = ref.reshape(u.shape[0], -1)[:, idx]
    data = lambda f: np.sqrt(np.mean((f.reshape(u.shape[0], -1)[:, idx] - vals) ** 2)) / (np.std(vals) + 1e-12)
    scale = residual_rms(P, ref) + 1e-12
    pr_c, pr_b = residual_rms(P, c_raw) / scale, 1.0
    for w in W:
        if np.isinf(w):
            row['residual_w_pde_only'] = bool(pr_c <= pr_b)
        else:
            row[f'residual_w_{w:g}'] = bool(data(c_raw) + w * pr_c <= data(ref) + w * pr_b)
    rows.append(row)
df = pd.DataFrame(rows)
out = []
for col in df.columns.drop('harmful'):
    a = df[col]
    out.append(dict(rule=col, accepted=int(a.sum()), harmful_accepted=int((a & df.harmful).sum()),
                    beneficial_found=float(a[~df.harmful].mean())))
pd.DataFrame(out).to_csv(ROOT / 'results' / 'fair_baselines.csv', index=False)
print(pd.DataFrame(out).to_string(index=False))
