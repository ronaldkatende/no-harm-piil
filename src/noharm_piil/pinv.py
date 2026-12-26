"""Grid-based physics-informed reconstruction from sparse sensors.

Minimises  mean_obs |u - y|^2 / s^2  +  w * mean |F(u)/scale|^2  +  smoothing
over all grid values u by damped Gauss-Newton, where F is a finite-difference
residual of the PDE. Only sensor data and the PDE are used: no initial or
boundary values and nothing derived from the hidden field.
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.interpolate import griddata, RBFInterpolator

KS_L = (100 / 16, 100 / 16 ** 2, 100 / 16 ** 4)


def _d1(n, h, periodic):
    D = sp.diags([-np.ones(n - 1), np.ones(n - 1)], [-1, 1], format='lil')
    if periodic:
        D[0, -1], D[-1, 0] = -1, 1
    else:                       # one-sided second order at the ends
        D[0, :3] = [-3, 4, -1]
        D[-1, -3:] = [1, -4, 3]
    return D.tocsr() / (2 * h)


def _dk(n, h, order, periodic):
    """Central difference of order 2, 3 or 4."""
    stencil = {2: {-1: 1, 0: -2, 1: 1}, 3: {-2: -.5, -1: 1, 1: -1, 2: .5},
               4: {-2: 1, -1: -4, 0: 6, 1: -4, 2: 1}}[order]
    D = sp.lil_matrix((n, n))
    for i in range(n):
        for off, v in stencil.items():
            j = i + off
            if periodic:
                D[i, j % n] += v
            elif 0 <= j < n:
                D[i, j] += v
    D = D.tocsr()
    if not periodic:            # no residual rows where the stencil is cut
        keep = np.ones(n)
        r = order // 2 if order != 3 else 2
        keep[:r] = keep[-r:] = 0
        D = sp.diags(keep) @ D
    return D / h ** order


class Physics:
    """Residual F(u) and its Jacobian for one named PDE."""

    def __init__(self, name, x, t, periodic):
        self.name, self.nx, self.nt = name, len(x), len(t)
        hx, ht = x[1] - x[0], t[1] - t[0]
        Ix, It = sp.identity(self.nx, format='csr'), sp.identity(self.nt, format='csr')
        op = lambda D: sp.kron(D, It, format='csr')
        self.Dt = sp.kron(Ix, _d1(self.nt, ht, False), format='csr')
        self.Dx = op(_d1(self.nx, hx, periodic))
        self.D2, self.D3, self.D4 = (op(_dk(self.nx, hx, k, periodic)) for k in (2, 3, 4))
        keep = np.ones((self.nx, self.nt))
        keep[:, 0] = keep[:, -1] = 0
        if not periodic:
            keep[:2] = keep[-2:] = 0
        self.W = sp.diags(keep.ravel())

    def __call__(self, u, jacobian=True):
        """u has shape (channels, nx*nt)."""
        n, W = self.name, self.W
        diag = sp.diags
        if n == 'nls':          # i h_t + h_xx/2 + |h|^2 h = 0, split in (a, b)
            a, b = u
            m = a * a + b * b
            Fa = -self.Dt @ b + .5 * (self.D2 @ a) + m * a
            Fb = self.Dt @ a + .5 * (self.D2 @ b) + m * b
            F = np.concatenate([W @ Fa, W @ Fb])
            if not jacobian:
                return F, None
            J = sp.bmat([[.5 * self.D2 + diag(3 * a * a + b * b), -self.Dt + diag(2 * a * b)],
                         [self.Dt + diag(2 * a * b), .5 * self.D2 + diag(a * a + 3 * b * b)]], format='csr')
            return F, sp.block_diag([W, W]) @ J
        v = u[0]
        ut, ux = self.Dt @ v, self.Dx @ v
        if n == 'burgers':
            F = ut + v * ux - (.01 / np.pi) * (self.D2 @ v)
            linear, adv = -(.01 / np.pi) * self.D2, 1.0
        elif n == 'allen_cahn':
            F = ut - 1e-4 * (self.D2 @ v) + 5 * v ** 3 - 5 * v
            linear, adv = -1e-4 * self.D2 + diag(15 * v * v - 5), 0.0
        elif n == 'kdv':
            F = ut + v * ux + .0025 * (self.D3 @ v)
            linear, adv = .0025 * self.D3, 1.0
        elif n == 'ks':
            l1, l2, l3 = KS_L
            F = ut + l1 * v * ux + l2 * (self.D2 @ v) + l3 * (self.D4 @ v)
            linear, adv = l2 * self.D2 + l3 * self.D4, l1
        else:
            raise ValueError(f'unknown PDE {n}')
        if not jacobian:
            return W @ F, None
        J = self.Dt + linear
        if adv:
            J = J + adv * (diag(v) @ self.Dx + diag(ux))
        return W @ F, W @ J


def interpolate(x, t, idx, values, shape, method='linear'):
    """Reference reconstruction: interpolation of the sensor readings."""
    X, T = np.meshgrid((x - x[0]) / np.ptp(x), (t - t[0]) / np.ptp(t), indexing='ij')
    pts = np.column_stack([X.ravel(), T.ravel()])
    out = []
    for ch in values:
        if method == 'rbf':
            z = RBFInterpolator(pts[idx], ch, neighbors=40, kernel='thin_plate_spline', smoothing=1e-3)(pts)
        else:
            z = griddata(pts[idx], ch, pts, method=method)
            bad = np.isnan(z)
            if bad.any():
                z[bad] = griddata(pts[idx], ch, pts[bad], method='nearest')
        out.append(z.reshape(shape))
    return np.stack(out)


def physics_reconstruct(physics, start, idx, values, *, weight=1.0, iterations=25, smooth=1e-4):
    """Damped Gauss-Newton (Levenberg-Marquardt) from a starting field."""
    channels, nx, nt = start.shape
    n = nx * nt
    u = start.reshape(channels, n).copy()
    scale_u = max(float(np.std(values)), 1e-6)
    M = sp.csr_matrix((np.ones(len(idx)), (np.arange(len(idx)), idx)), shape=(len(idx), n))
    M = sp.block_diag([M] * channels, format='csr')
    y = np.concatenate(values)
    F0, _ = physics(u, jacobian=False)
    scale_f = max(float(np.sqrt(np.mean(F0 ** 2))), scale_u)
    a = 1 / (scale_u * np.sqrt(len(y)) * .1)          # sensors trusted to ~10% of spread
    b = np.sqrt(weight) / (scale_f * np.sqrt(len(F0)))
    R = sp.block_diag([sp.vstack([physics.D2 * (1 / nx) ** 2 * (physics.nx > 0),
                                  sp.kron(sp.identity(nx), _dk(nt, 1.0, 2, False))])] * channels, format='csr')
    R = R.multiply(np.sqrt(smooth / n) / scale_u).tocsr()

    def residual(z, jac):
        F, J = physics(z, jacobian=jac)
        r = np.concatenate([a * (M @ z.ravel() - y), b * F, R @ z.ravel()])
        return r, (sp.vstack([a * M, b * J, R], format='csr') if jac else None)

    lam = 1e-6
    r, J = residual(u, True)
    cost = r @ r
    for _ in range(iterations):
        A = (J.T @ J).tocsc()
        g = J.T @ r
        step = spsolve(A + lam * sp.diags(A.diagonal() + 1e-12), -g, permc_spec='COLAMD')
        trial = u + step.reshape(u.shape)
        rt, _ = residual(trial, False)
        if np.isfinite(rt).all() and rt @ rt < cost:
            gain = (cost - rt @ rt) / cost
            u, cost = trial, rt @ rt
            r, J = residual(u, True)
            lam = max(lam / 5, 1e-9)
            if gain < 1e-3:
                break
        else:
            lam *= 20
            if lam > 1e6:
                break
    return u.reshape(channels, nx, nt)


def residual_rms(physics, field):
    F, _ = physics(field.reshape(field.shape[0], -1), jacobian=False)
    return float(np.sqrt(np.mean(F ** 2)))
