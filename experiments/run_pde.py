"""Five public PDE fields: build candidates from sensors, then decide what to trust.

Stage 1 (fit) saves every reconstruction. Stage 2 (decide) applies four rules to
the same fields; the hidden truth is used only to simulate sensor readings and to
score the decisions.

    python experiments/run_pde.py fit --seeds 1 2 3
    python experiments/run_pde.py decide
"""
import argparse, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from noharm_piil.fields import load, SPECS
from noharm_piil.pinv import Physics, interpolate, physics_reconstruct, residual_rms
from noharm_piil.audit import certify_field, true_difference

ROOT = Path(__file__).resolve().parents[1]
FRACTIONS, NOISE = (.03, .05, .10, .20), (.0, .02)
WEIGHTS = (.1, 1.0, 10.0)


def overfit_candidate(base, rng, amplitude=.2):
    """Adversarial challenge: matches the training sensors, wrong in between."""
    c, nx, nt = base.shape
    X = np.linspace(0, 2 * np.pi, nx, endpoint=False)[:, None]
    T = np.linspace(0, 2 * np.pi, nt, endpoint=False)[None, :]
    bump = np.sin((nx // 5) * X + rng.uniform(0, 6)) * np.cos((nt // 5) * T + rng.uniform(0, 6))
    return base + amplitude * base.std() * np.sqrt(2) * bump[None]


def fit_case(name, frac, noise, seed):
    x, t, u = load(name)
    rng = np.random.default_rng([seed, int(frac * 1000), int(noise * 1000), list(SPECS).index(name)])
    shape, n = u.shape, u.shape[1] * u.shape[2]
    lo, hi = SPECS[name]['bounds']
    idx = rng.choice(n, int(frac * n), replace=False)
    eta = 3 * noise * float(u.std())
    sigma = noise * float(u.std())
    vals = u.reshape(shape[0], -1)[:, idx]
    if noise:
        vals = vals + np.clip(rng.normal(0, sigma, vals.shape), -eta, eta)
    P = Physics(name, x, t, SPECS[name]['periodic'])
    reference = interpolate(x, t, idx, vals, shape[1:])
    rbf = interpolate(x, t, idx, vals, shape[1:], 'rbf')
    # Physics weight chosen by holding out a fifth of the TRAINING sensors.
    k = len(idx) // 5
    fit_i, val_i = idx[k:], idx[:k]
    start = interpolate(x, t, fit_i, vals[:, k:], shape[1:])
    scores = {}
    for w in WEIGHTS:
        z = physics_reconstruct(P, start, fit_i, vals[:, k:], weight=w, iterations=12)
        err = float(np.mean((z.reshape(shape[0], -1)[:, val_i] - vals[:, :k]) ** 2))
        scores[w] = err if np.isfinite(err) else np.inf
    weight = min(scores, key=scores.get)
    physics = physics_reconstruct(P, reference, idx, vals, weight=weight, iterations=15)
    fields = dict(physics=physics, rbf=rbf, smooth=gaussian_filter(reference, sigma=(0, 2, 2)),
                  overfit=overfit_candidate(reference, rng))
    observed = np.zeros((shape[1], shape[2]), bool)
    observed.ravel()[idx] = True
    # The score used by the v0.1 style of rule: data misfit plus PDE residual.
    scale_r = residual_rms(P, reference) + 1e-12
    def score(z):
        data = np.sqrt(np.mean((z.reshape(shape[0], -1)[:, idx] - vals) ** 2)) / (np.std(vals) + 1e-12)
        return float(data + .15 * residual_rms(P, z) / scale_r)
    meta = dict(weight=weight, eta=eta, sigma=sigma,
                score_reference=score(reference), **{f'score_{k}': score(v) for k, v in fields.items()},
                holdout_reference=float(np.mean((start.reshape(shape[0], -1)[:, val_i] - vals[:, :k]) ** 2)))
    return reference, fields, observed, u, meta


def fit(args):
    out = ROOT / 'data_cache' / 'fits'
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for name in args.datasets:
            for frac in FRACTIONS:
                for noise in NOISE:
                    path = out / f'{name}_{int(frac*100):02d}_{int(noise*100):02d}_{seed}.npz'
                    if path.exists():
                        continue
                    t0 = time.time()
                    ref, fields, observed, u, meta = fit_case(name, frac, noise, seed)
                    np.savez_compressed(path, reference=ref, observed=observed,
                                        meta=np.array([meta], dtype=object), **{f'c_{k}': v for k, v in fields.items()})
                    print(path.name, f'{time.time()-t0:.1f}s', flush=True)


def decide(args):
    rows = []
    for path in sorted((ROOT / 'data_cache' / 'fits').glob('*.npz')):
        name = path.stem.rsplit('_', 3)[0]
        frac, noise, seed = (int(v) for v in path.stem.rsplit('_', 3)[1:])
        z = np.load(path, allow_pickle=True)       # written by fit() above
        meta, ref, observed = z['meta'][0], z['reference'], z['observed']
        _, _, u = load(name)
        bounds = SPECS[name]['bounds']
        eta, sigma = meta['eta'], meta['sigma']
        eligible = np.broadcast_to(~observed, u.shape).copy()
        flat = u.ravel()
        for j, cand in enumerate(('physics', 'rbf', 'smooth', 'overfit')):
            c = z[f'c_{cand}']
            truth_d = true_difference(c, ref, u, bounds, eligible)
            base_mse = float(np.mean((np.clip(ref, *bounds) - u)[eligible] ** 2))
            row = dict(dataset=name, fraction=frac / 100, noise=noise / 100, seed=seed, candidate=cand,
                       true_delta=truth_d, reference_mse=base_mse,
                       relative_change=truth_d / (base_mse + 1e-15), harmful=truth_d > 0,
                       residual_rule=meta[f'score_{cand}'] <= meta['score_reference'],
                       disagreement=float(np.mean(np.abs(c - ref) > 1e-3)))
            # Point-estimate rule: 200 fresh uniform sensors, accept if mean difference < 0.
            rng = np.random.default_rng([seed, frac, noise, j, 99])
            pool = np.flatnonzero(eligible.ravel())
            pick = rng.choice(pool, 200)
            y = flat[pick] + (np.clip(rng.normal(0, sigma, 200), -eta, eta) if sigma else 0)
            cc, bb = np.clip(c, *bounds).ravel()[pick], np.clip(ref, *bounds).ravel()[pick]
            row['point_rule'] = bool(np.mean((cc - y) ** 2 - (bb - y) ** 2) < 0)
            for design in ('uniform', 'targeted'):
                noise_rng = np.random.default_rng([seed, frac, noise, j, 7])
                read = lambda i: flat[i] + (np.clip(noise_rng.normal(0, sigma), -eta, eta) if sigma else 0.0)
                cert = certify_field(c, ref, read, bounds=bounds, noise_bound=eta, eligible=eligible,
                                     max_reads=args.reads, design=design,
                                     seed=[seed, frac, noise, j, len(design)])
                row[f'{design}_accept'] = cert.accepted
                row[f'{design}_reads'] = cert.reads
            rows.append(row)
    df = pd.DataFrame(rows)
    (ROOT / 'results').mkdir(exist_ok=True)
    df.to_csv(ROOT / 'results' / 'pde_decisions.csv', index=False)
    summary = []
    for rule in ('residual_rule', 'point_rule', 'uniform_accept', 'targeted_accept'):
        acc = df[rule].astype(bool)
        summary.append(dict(rule=rule.replace('_accept', '_certificate'), decisions=len(df),
                            accepted=int(acc.sum()), harmful_accepted=int((acc & df.harmful).sum()),
                            harm_among_accepted=float(df.harmful[acc].mean()) if acc.any() else 0.0,
                            beneficial_found=float(acc[~df.harmful].mean()),
                            large_gains_found=float(acc[df.relative_change < -.5].mean())))
    s = pd.DataFrame(summary)
    s.to_csv(ROOT / 'results' / 'pde_rule_summary.csv', index=False)
    print(s.to_string(index=False))
    print(df.groupby(['dataset', 'candidate'])[['relative_change', 'residual_rule', 'uniform_accept',
                                                'targeted_accept', 'targeted_reads']].mean().to_string())


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('stage', choices=['fit', 'decide'])
    ap.add_argument('--datasets', nargs='+', default=list(SPECS))
    ap.add_argument('--seeds', type=int, nargs='+', default=[1, 2, 3])
    ap.add_argument('--reads', type=int, default=3000)
    a = ap.parse_args()
    (fit if a.stage == 'fit' else decide)(a)
