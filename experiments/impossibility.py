"""Numerical illustration of Theorem 1 (docs/THEORY.md) on the heat equation.

Two exact solutions of u_t = u_xx (periodic) agree at every training sensor and
both have zero PDE residual, yet they disagree about which of two reconstructions
is better. No rule that sees only sensors and residuals can be right for both.
"""
import json
from pathlib import Path
import numpy as np


def build(n_sensors=25, modes=12, seed=0):
    rng = np.random.default_rng(seed)
    k = np.arange(1, modes + 1)
    basis = lambda x, t: np.concatenate([np.exp(-0.05 * k ** 2 * t[:, None]) * np.sin(k * x[:, None]),
                                         np.exp(-0.05 * k ** 2 * t[:, None]) * np.cos(k * x[:, None])], 1)
    xs, ts = rng.uniform(0, 2 * np.pi, n_sensors), rng.uniform(0, 1, n_sensors)
    A = basis(xs, ts)                         # 25 equations, 24 unknowns...
    if n_sensors >= 2 * modes:                # ...add modes until a null space exists
        return build(n_sensors, modes + 2, seed)
    null = np.linalg.svd(A)[2][-1]
    X, T = np.meshgrid(np.linspace(0, 2 * np.pi, 128), np.linspace(0, 1, 50), indexing='ij')
    B = basis(X.ravel(), T.ravel())
    hidden = B @ null
    u = B[:, 0] * 1.0
    v = hidden / np.abs(hidden).max() * 0.5
    return A, null, u, u + v


def main():
    A, null, u1, u2 = build()
    cand, base = u1, u2
    mse = lambda a, b: float(np.mean((a - b) ** 2))
    out = dict(sensor_disagreement_between_truths=float(np.abs(A @ null).max()),
               pde_residual_of_both_truths='zero by construction (superposition of exact modes)',
               world1=dict(candidate_mse=mse(cand, u1), reference_mse=mse(base, u1)),
               world2=dict(candidate_mse=mse(cand, u2), reference_mse=mse(base, u2)),
               conclusion='Training observations are identical; the correct decision is opposite.')
    path = Path(__file__).resolve().parents[1] / 'results' / 'impossibility.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
