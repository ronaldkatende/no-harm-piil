"""Reconstruct missing humidity between six-hourly observations. Offline replay."""
from pathlib import Path
from importlib.metadata import distribution
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from noharm_piil.audit import certify_field


def main():
    path = distribution('nycflights13').locate_file('nycflights13/data/weather.csv')
    data = pd.read_csv(path, parse_dates=['time_hour'])
    rows = []
    for i, (site, df) in enumerate(data.groupby('origin')):
        h = df.set_index('time_hour').humid.sort_index().asfreq('h')
        anchors = h.where(h.index.hour % 6 == 0)
        left, right = anchors.ffill(limit=5), anchors.bfill(limit=5)
        mask = (h.index.hour % 6 != 0) & left.notna() & right.notna() & h.notna()
        b = left[mask].to_numpy()
        next_h = right[mask].to_numpy()
        t = np.asarray(h.index.hour[mask] % 6) / 6
        u = h[mask].to_numpy()
        assert np.all((0 <= u) & (u <= 100))
        for j, (method, c) in enumerate([('linear', b + t * (next_h - b)),
                                         ('constant_50', np.full_like(b, 50.))]):
            for design in ('targeted', 'uniform'):
                for repeat in range(30):
                    seen = set()

                    def read(k):
                        seen.add(k)
                        return u[k]

                    cert = certify_field(c, b, read, bounds=(0., 100.), noise_bound=0.,
                                         alpha=.05, epsilon=0., design=design,
                                         max_reads=3000, seed=2026 + 2*i + j + 10*repeat)
                    mse = lambda x: np.mean((x - u)**2)
                    rows.append(dict(repeat=repeat, site=site, method=method, design=design, held_out=len(u),
                                     reference_mse=mse(b), candidate_mse=mse(c),
                                     accepted=cert.accepted, reads=cert.reads, unique=len(seen),
                                     p_value=cert.p_value, harmful_accept=cert.accepted and mse(c) > mse(b)))
    result = pd.DataFrame(rows)
    result.to_csv(ROOT / 'results/weather.csv', index=False)
    print(result.groupby(['site','method','design']).agg(
        accepted=('accepted','sum'), median_reads=('reads','median'),
        harmful=('harmful_accept','sum')))


if __name__ == '__main__':
    main()
