import numpy as np
import pytest
from noharm_piil.audit import certify_field, certified_mosaic, select_and_certify, true_difference

B = (-2.0, 2.0)


def setup(seed=0, n=2000):
    rng = np.random.default_rng(seed)
    u = np.sin(np.linspace(0, 6, n))
    b = u + .3 * rng.normal(size=n)
    return rng, u, b


def test_better_candidate_is_certified_with_noisy_sensors():
    rng, u, b = setup()
    c = u + .02 * rng.normal(size=u.size)
    r = certify_field(c, b, lambda i: u[i] + rng.uniform(-.1, .1), bounds=B, noise_bound=.1, max_reads=4000)
    assert r.accepted and r.reads < 4000


def test_worse_candidate_is_rejected():
    rng, u, b = setup()
    c = u + .6 * rng.normal(size=u.size)
    assert not certify_field(c, b, lambda i: u[i], bounds=B, max_reads=2000).accepted


@pytest.mark.parametrize('design', ['uniform', 'targeted'])
def test_false_certification_rate_at_the_boundary(design):
    """Candidate exactly as good as the reference: accept at most alpha of the time."""
    u = np.zeros(200)
    b = np.full(200, .5)
    c = np.full(200, -.5)
    assert true_difference(c, b, u, B) == 0
    hits = 0
    for seed in range(400):
        noise = np.random.default_rng([seed, 1])
        r = certify_field(c, b, lambda i: u[i] + noise.uniform(-1, 1), bounds=B, noise_bound=1.0,
                          design=design, alpha=.1, max_reads=300, seed=seed)
        hits += r.accepted
    assert hits / 400 <= .1


def test_targeted_design_is_unbiased():
    rng, u, b = setup(3, 50)
    c = b.copy()
    c[:5] += .4
    lo, hi = B
    d = c - b
    mid = (c + b) / 2
    h = 2 * np.maximum(mid - lo, hi - mid)
    q = np.abs(d) * h / np.sum(np.abs(d) * h)
    z = np.divide(d * (c + b - 2 * u), u.size * q, out=np.zeros_like(q), where=q > 0)
    assert np.sum(q * z) == pytest.approx(true_difference(c, b, u, B))


def test_identical_fields_and_range_guard():
    _, u, b = setup()
    assert certify_field(b, b, None, bounds=B).accepted
    with pytest.raises(ValueError):
        certify_field(u, b, lambda i: 99.0, bounds=B)


def test_mosaic_takes_only_the_good_region():
    rng, u, b = setup()
    c = u.copy()
    c[1000:] = b[1000:] + .8
    regions = (np.arange(u.size) >= 1000).astype(int)
    out, certs = certified_mosaic(c, b, lambda i: u[i], regions, bounds=B, max_reads=3000)
    assert certs[0].accepted and not certs[1].accepted
    assert np.mean((out - u) ** 2) < np.mean((b - u) ** 2)


def test_selection_picks_the_certified_one():
    rng, u, b = setup()
    best, _ = select_and_certify(dict(good=u + .01, bad=b + 1), b, lambda i: u[i], bounds=B, max_reads=3000)
    assert best == 'good'


def test_residual_blindness_construction():
    import sys, pathlib
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'experiments'))
    from impossibility import build
    A, null, u1, u2 = build()
    assert np.abs(A @ null).max() < 1e-10
    assert np.mean((u1 - u2) ** 2) > 1e-3


def test_measure_as_you_go_workflow(tmp_path):
    import json
    import pandas as pd
    from noharm_piil.__main__ import main
    rng, u, b = setup(1, 400)
    c = u + .01 * rng.normal(size=u.size)
    pd.DataFrame(dict(id=range(u.size), candidate=c, reference=b)).to_csv(tmp_path / 'f.csv', index=False)
    lock = str(tmp_path / 'lock')
    main(['lock', '--fields', str(tmp_path / 'f.csv'), '--low', '-2', '--high', '2', '--noise', '0',
          '--seed', '4', '--out', lock])
    have = {}
    for _ in range(60):
        pd.DataFrame(dict(draw=list(have), value=list(have.values()))).to_csv(tmp_path / 'r.csv', index=False)
        main(['certify', '--lock', lock, '--readings', str(tmp_path / 'r.csv'), '--out', str(tmp_path / 'o.json')])
        out = json.loads((tmp_path / 'o.json').read_text())
        if out['status'] != 'NEEDS_READINGS':
            break
        have.update({m['draw']: u[int(m['id'])] for m in out['measure_next']})
    assert out['status'] == 'CERTIFIED'
    direct = certify_field(c, b, lambda i: u[i], bounds=B, max_reads=3000, seed=4)
    assert direct.reads == out['readings_used']


def test_holdout_certificate():
    from noharm_piil.audit import certify_holdout
    rng, u, b = setup(2, 6000)
    assert certify_holdout(u, b, u, bounds=B, max_change=1.0).accepted
    assert not certify_holdout(b + .5, b, u, bounds=B, max_change=1.0).accepted
