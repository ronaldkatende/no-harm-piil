"""Measure-as-you-go certification for your own fields.

fields.csv : one row per point: id, candidate, reference  (optional: eligible 0/1)
readings.csv : draw, value   (value measured at the location listed for that draw)

    python -m noharm_piil lock --fields fields.csv --low -1 --high 1 --noise 0.05 --out lock
    python -m noharm_piil certify --lock lock                       # lists what to measure
    python -m noharm_piil certify --lock lock --readings readings.csv
"""
import argparse, hashlib, json, secrets, sys
from pathlib import Path
import numpy as np
import pandas as pd
from .audit import certify_field, planned_draws


class _Stop(Exception):
    pass


def _load(lock):
    spec = json.loads((lock / 'lock.json').read_text())
    path = lock / 'fields.locked.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec['sha256']:
        raise ValueError('locked fields were modified')
    f = pd.read_csv(path, dtype={'id': str}, keep_default_na=False)
    eligible = f.eligible.astype(bool).to_numpy() if 'eligible' in f else None
    kw = dict(bounds=(spec['low'], spec['high']), noise_bound=spec['noise'], eligible=eligible,
              max_reads=spec['max_reads'], seed=spec['seed'])
    return spec, f, kw


def certify(lock, readings=None, request=100):
    lock = Path(lock)
    spec, f, kw = _load(lock)
    if request <= 0:
        raise ValueError('request must be positive')
    have = {}
    if readings:
        r = pd.read_csv(readings).dropna(subset=['value'])
        r['draw'] = pd.to_numeric(r.draw, errors='raise').astype(float)
        if not np.isfinite(r.draw).all() or not np.all(r.draw == np.floor(r.draw)) or (r.draw < 0).any() or (r.draw >= spec['max_reads']).any():
            raise ValueError('draw must be an integer in the locked range')
        if r.draw.duplicated().any():
            raise ValueError('duplicate draw numbers')
        have = dict(zip(r.draw.astype(int), r.value.astype(float)))
    used = []

    def read(i):
        k = len(used)
        if k not in have:
            raise _Stop
        used.append(k)
        return have[k]

    try:
        cert = certify_field(f.candidate, f.reference, read, epsilon=spec['epsilon'],
                             alpha=spec['alpha'], **kw)
        return dict(status='CERTIFIED' if cert.accepted else 'NOT_CERTIFIED_BUDGET_SPENT',
                    readings_used=cert.reads, p_value=cert.p_value, measure_next=[])
    except _Stop:
        draws = planned_draws(f.candidate, f.reference, **kw)
        start = len(used)
        nxt = [dict(draw=k, id=str(f.id.iloc[draws[k]]))
               for k in range(start, min(start + request, len(draws)))]
        return dict(status='NEEDS_READINGS', readings_used=start, measure_next=nxt)


def main(argv=None):
    p = argparse.ArgumentParser(prog='noharm_piil', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    q = s.add_parser('lock')
    q.add_argument('--fields', required=True)
    q.add_argument('--low', type=float, required=True)
    q.add_argument('--high', type=float, required=True)
    q.add_argument('--noise', type=float, required=True, help='hard bound on reading error')
    q.add_argument('--epsilon', type=float, default=0.0)
    q.add_argument('--alpha', type=float, default=.05)
    q.add_argument('--max-reads', type=int, default=3000)
    q.add_argument('--seed', type=int)
    q.add_argument('--out', required=True)
    q = s.add_parser('certify')
    q.add_argument('--lock', required=True)
    q.add_argument('--readings')
    q.add_argument('--request', type=int, default=100)
    q.add_argument('--out')
    a = p.parse_args(argv)
    try:
        if a.cmd == 'lock':
            f = pd.read_csv(a.fields, dtype={'id': str})
            if not {'id', 'candidate', 'reference'} <= set(f.columns) or f.id.duplicated().any() or f.id.isna().any():
                raise ValueError('need unique id plus candidate and reference columns')
            if 'eligible' in f and not f.eligible.isin([0,1]).all():
                raise ValueError('eligible must contain 0/1')
            certify_field(f.candidate, f.reference, None, bounds=(a.low,a.high), noise_bound=a.noise, epsilon=a.epsilon, alpha=a.alpha, max_reads=0, eligible=f.eligible.astype(bool).to_numpy() if 'eligible' in f else None)
            if a.max_reads < 0:
                raise ValueError('negative budget')
            out = Path(a.out)
            out.mkdir(parents=True)
            path = out / 'fields.locked.csv'
            f.to_csv(path, index=False)
            (out / 'lock.json').write_text(json.dumps(dict(
                low=a.low, high=a.high, noise=a.noise, epsilon=a.epsilon, alpha=a.alpha,
                max_reads=a.max_reads, seed=secrets.randbits(63) if a.seed is None else a.seed,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest()), indent=2))
            print(f'Locked in {out}')
            return
        r = certify(a.lock, a.readings, a.request)
        if a.out:
            Path(a.out).write_text(json.dumps(r, indent=2))
        print(json.dumps(r if len(r['measure_next']) <= 10 else
                         {**r, 'measure_next': r['measure_next'][:10] + ['... see --out file']}, indent=2))
    except (ValueError, OSError, KeyError) as e:
        p.exit(2, f'Error: {e}\n')


if __name__ == '__main__':
    main()
