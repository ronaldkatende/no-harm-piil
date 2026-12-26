"""Margin set exactly at the true difference (null true): how often do we certify?"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from noharm_piil.fields import load, SPECS
from noharm_piil.audit import certify_field, true_difference

rows = []
for name in SPECS:
    z = np.load(ROOT / 'data_cache' / 'fits' / f'{name}_05_00_1.npz', allow_pickle=True)
    _, _, u = load(name)
    b, obs, bounds = z['reference'], z['observed'], SPECS[name]['bounds']
    eligible = np.broadcast_to(~obs, u.shape).copy()
    c, flat = z['c_rbf'], u.ravel()
    eps = true_difference(c, b, u, bounds, eligible)
    hits = sum(certify_field(c, b, lambda i: flat[i], bounds=bounds, eligible=eligible, epsilon=eps,
                             max_reads=1500, seed=s).accepted for s in range(400))
    lo, hi = bounds
    where = np.flatnonzero(eligible.ravel())
    cc, bb = np.clip(c, lo, hi).ravel()[where], np.clip(b, lo, hi).ravel()[where]
    mid = (cc + bb) / 2
    w = np.abs(cc - bb) * 2 * np.maximum(mid - lo, hi - mid)
    q = w / w.sum()
    naive = 0
    for s in range(400):
        k = np.random.default_rng([s, 3]).choice(where.size, 1000, p=q)
        y = flat[where[k]]
        naive += np.mean(((cc[k] - y) ** 2 - (bb[k] - y) ** 2) / (where.size * q[k])) < eps
    rows.append(dict(plain_mean_false_accept=naive / 400, dataset=name, true_difference=eps, repetitions=400, max_reads=1500,
                     false_certification_rate=hits / 400, nominal=.05))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(ROOT / 'results' / 'calibration.csv', index=False)
