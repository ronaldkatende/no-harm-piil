"""Public PDE benchmark fields (Raissi et al. PINNs repository) on coarse grids."""
import os, urllib.request
from pathlib import Path
import numpy as np
from scipy.io import loadmat

CACHE = Path(os.environ.get('NOHARM_DATA', 'data_cache'))
BASE = 'https://raw.githubusercontent.com/maziarraissi/PINNs/master/'

# bounds: a-priori physical range a sensor is declared to stay within. The audit
# is only valid if it holds; the code raises when a reading violates it.
SPECS = {
    'burgers': dict(file='burgers_shock.mat', url='appendix/Data/', x_step=2, t_step=1, periodic=False, bounds=(-1.2, 1.2)),
    'allen_cahn': dict(file='AC.mat', url='main/Data/', x_step=4, t_step=2, periodic=True, bounds=(-1.2, 1.2)),
    'kdv': dict(file='KdV.mat', url='main/Data/', x_step=4, t_step=2, periodic=True, bounds=(-1.5, 3.0)),
    'nls': dict(file='NLS.mat', url='main/Data/', x_step=2, t_step=2, periodic=True, bounds=(-4.5, 4.5)),
    'ks': dict(file='KS.mat', url='main/Data/', x_step=4, t_step=2, periodic=True, bounds=(-3.0, 3.0)),
}


def load(name):
    """Return x, t, u with u shaped (channels, nx, nt)."""
    spec = SPECS[name]
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / spec['file']
    if not path.exists():
        tmp = path.with_suffix('.part')
        urllib.request.urlretrieve(BASE + spec['url'] + spec['file'], tmp)
        tmp.replace(path)
    d = loadmat(path)
    x = np.ravel(d['x']).astype(float)
    t = np.ravel(d['t'] if 't' in d else d['tt']).astype(float)
    u = np.asarray(d['usol'] if 'usol' in d else d['uu'])
    if spec['periodic'] and np.isclose(x[-1] - x[0], 2.0) and len(x) % 2 == 1:
        x, u = x[:-1], u[:-1]           # drop the duplicated periodic end point
    x, t, u = x[::spec['x_step']], t[::spec['t_step']], u[::spec['x_step'], ::spec['t_step']]
    channels = np.stack([u.real, u.imag]) if np.iscomplexobj(u) else u[None].astype(float)
    return x, t, channels
