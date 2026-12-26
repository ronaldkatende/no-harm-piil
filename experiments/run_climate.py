"""Real observation-derived fields: global monthly sea surface temperature.

NOAA ERSSTv5 (xarray tutorial copy). Anomalies are relative to the 1970-2009
monthly climatology. Candidates are learned from 1970-2009 only; decisions are
made month by month on 2010-2021. ERSST is itself a smoothed analysis of ship and
buoy observations, so this tests the workflow on real variability, not on raw
instruments. Grid cells are weighted equally (not by area).
"""
import argparse, sys, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
import xarray as xr
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from noharm_piil.audit import certify_field, certified_mosaic, true_difference
from noharm_piil.fields import CACHE

ROOT = Path(__file__).resolve().parents[1]
BOUNDS = (-12.0, 12.0)          # declared physical range of a monthly SST anomaly, K


def load():
    path = CACHE / 'ersstv5.nc'
    if not path.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve('https://raw.githubusercontent.com/pydata/xarray-data/master/ersstv5.nc', path)
    ds = xr.open_dataset(path)
    sst = ds.sst.values.astype(float)
    years = ds.time.dt.year.values
    month = ds.time.dt.month.values
    ocean = np.isfinite(sst).all(0)
    train = years < 2010
    clim = np.stack([sst[train & (month == m)].mean(0) for m in range(1, 13)])
    anomaly = sst - clim[month - 1]
    lat, lon = np.meshgrid(ds.lat.values, ds.lon.values, indexing='ij')
    la, lo = np.radians(lat[ocean]), np.radians(lon[ocean])
    xyz = np.column_stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)])
    regions = np.digitize(lat[ocean], [-30, 0, 30])     # four latitude bands
    return anomaly[train][:, ocean], anomaly[~train][:, ocean], xyz, regions


def idw(xyz, idx, values, k=8):
    dist, nb = cKDTree(xyz[idx]).query(xyz, k=k)
    w = 1 / (dist ** 2 + 1e-6)
    return (w * values[nb]).sum(1) / w.sum(1)


def pod_estimate(mean, basis, variance, idx, values, noise_var):
    """Gappy POD with a Gaussian prior taken from the training period."""
    A = basis[:, idx].T
    G = A.T @ A / noise_var + np.diag(1 / variance)
    coef = np.linalg.solve(G, A.T @ (values - mean[idx]) / noise_var)
    return mean + coef @ basis


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stations', type=int, default=200)
    ap.add_argument('--noise', type=float, default=.1)
    ap.add_argument('--reads', type=int, default=3000)
    a = ap.parse_args()
    train, test, xyz, regions = load()
    N = train.shape[1]
    mean = train.mean(0)
    U, S, Vt = np.linalg.svd(train - mean, full_matrices=False)
    r = 40
    basis, variance = Vt[:r], S[:r] ** 2 / len(train)
    rng = np.random.default_rng(2026)
    eta = 3 * a.noise
    noisy = lambda v, g: v + np.clip(g.normal(0, a.noise, np.shape(v)), -eta, eta)
    rows, mosaics = [], []
    for month, u in enumerate(test):
        stations = rng.choice(N, a.stations, replace=False)
        obs = noisy(u[stations], rng)
        reference = idw(xyz, stations, obs)
        pod = pod_estimate(mean, basis, variance, stations, obs, a.noise ** 2 + .1)
        candidates = dict(
            learned_pod=pod,
            stale_pod=pod_estimate(mean, basis, variance, stations, np.roll(obs, 7), a.noise ** 2 + .1),
            climatology=np.zeros(N),
            overconfident=1.6 * reference)
        eligible = np.ones(N, bool)
        eligible[stations] = False
        for j, (name, field) in enumerate(candidates.items()):
            truth_d = true_difference(field, reference, u, BOUNDS, eligible)
            base = float(np.mean((np.clip(reference, *BOUNDS) - u)[eligible] ** 2))
            row = dict(month=month, candidate=name, true_delta=truth_d, relative_change=truth_d / base,
                       harmful=truth_d > 0)
            g = np.random.default_rng([month, j, 1])
            pick = g.choice(np.flatnonzero(eligible), 200)
            y = noisy(u[pick], g)
            row['point_rule'] = bool(np.mean((field[pick] - y) ** 2 - (reference[pick] - y) ** 2) < 0)
            # Stronger simple rules: mean difference with as many readings as the budget.
            where = np.flatnonzero(eligible)
            cc, rr = np.clip(field, *BOUNDS)[where], np.clip(reference, *BOUNDS)[where]
            mid = (cc + rr) / 2
            w = np.abs(cc - rr) * 2 * np.maximum(mid - (BOUNDS[0] - eta), (BOUNDS[1] + eta) - mid)
            for design, q in (('uniform', np.full(where.size, 1 / where.size)), ('targeted', w / w.sum())):
                g2 = np.random.default_rng([month, j, 5, len(design)])
                k = g2.choice(where.size, a.reads, p=q)
                y2 = noisy(u[where[k]], g2)
                diff = (cc[k] - y2) ** 2 - (rr[k] - y2) ** 2
                row[f'mean_{design}_full'] = bool(np.mean(diff / (where.size * q[k])) < 0)
            for design in ('uniform', 'targeted'):
                noise_rng = np.random.default_rng([month, j, 2])
                cert = certify_field(field, reference, lambda i: noisy(u[i], noise_rng), bounds=BOUNDS,
                                     noise_bound=eta, eligible=eligible, max_reads=a.reads,
                                     design=design, seed=[month, j, len(design)])
                row[f'{design}_accept'] = cert.accepted
                row[f'{design}_reads'] = cert.reads
            rows.append(row)
        noise_rng = np.random.default_rng([month, 3])
        out, certs = certified_mosaic(pod, reference, lambda i: noisy(u[i], noise_rng), regions,
                                      bounds=BOUNDS, noise_bound=eta, eligible=eligible,
                                      max_reads=a.reads, seed=month * 10)
        err = lambda z: float(np.mean((z - u)[eligible] ** 2))
        mosaics.append(dict(month=month, reference_mse=err(reference), candidate_mse=err(pod),
                            mosaic_mse=err(out), regions_accepted=sum(c.accepted for c in certs.values()),
                            harmful_region_accepted=any(
                                c.accepted and true_difference(pod, reference, u, BOUNDS, eligible & (regions == g)) > 0
                                for g, c in certs.items())))
        if month % 24 == 0:
            print('month', month, flush=True)
    df, mos = pd.DataFrame(rows), pd.DataFrame(mosaics)
    (ROOT / 'results').mkdir(exist_ok=True)
    df.to_csv(ROOT / 'results' / 'climate_decisions.csv', index=False)
    mos.to_csv(ROOT / 'results' / 'climate_mosaic.csv', index=False)
    print(df.groupby('candidate')[['relative_change', 'harmful', 'point_rule', 'uniform_accept',
                                   'targeted_accept', 'uniform_reads', 'targeted_reads']].mean().T.to_string())
    print(mos.mean())


if __name__ == '__main__':
    main()
