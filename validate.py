"""Run from an extracted repository. Keep the paper and validation snapshots intact."""
import hashlib
from importlib.metadata import distribution, version
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import pandas as pd

ROOT = Path(__file__).resolve().parent
CML = (ROOT / 'src/constraintml_frontier').is_dir()
SCRIPTS = ['run_v1', 'class_check', 'airport_check', 'field_study', 'lazy_study', 'null_stress'] if CML else ['run_climate', 'weather', 'spline_study', 'null_stress']


def manifest(cache):
    data = distribution('nycflights13').locate_file('nycflights13/data')
    paths = [data / 'weather.csv']
    paths += [data / 'flights.csv.zip', cache / 'adult.data', cache / 'diamonds.csv'] if CML else [cache / 'ersstv5.nc']
    deps = ['numpy', 'pandas', 'scipy', 'nycflights13', 'pytest']
    deps += ['scikit-learn'] if CML else ['xarray', 'netCDF4']
    return dict(python=platform.python_version(), system=platform.system(),
                packages={k: version(k) for k in deps},
                sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})


def check(folder):
    def read(name, size, keys):
        d = pd.read_csv(folder / (name + '.csv'))
        if len(d) != size or d.duplicated(keys).any() or d.isna().any().any():
            raise ValueError('Incomplete or duplicate rows in ' + name)
        return d

    if CML:
        a = read('cascade_results', 15, ['dataset','seed'])
        b = read('class_check', 30, ['dataset','seed','mode'])
        c = read('airport_check', 30, ['seed','origin','mode'])
        print(a.groupby('dataset')[['feature_cost_saving','true_delta','labels_bought']].mean())
        print(b.groupby(['dataset','mode']).certified.sum())
        print(c.groupby('mode').delta.max())
        bad = ((a.certified_rung >= 0) & (a.true_delta >= .01)).sum()
        bad += (b.certified & (b['mode']=='guarded') &
                (b[['true_delta','true_delta_class0','true_delta_class1']].max(axis=1)>=.01)).sum()
        bad += ((c.batch_rung>=0) & (c['mode']=='by_origin') & (c.delta>=.01)).sum()
    else:
        spl = read("spline_study",720,["site","method","repeat","design"])
        null = read("null_stress",6,["site","design"])
        assert (null.budget==1500).all() and (spl.reads<=3000).all()
        a = read('climate_decisions', 576, ['month','candidate'])
        b = read('climate_mosaic', 144, ['month'])
        c = read('weather', 360, ['repeat','site','method','design'])
        print(a.groupby('candidate')[['targeted_accept','uniform_accept','harmful']].sum())
        print(b[['reference_mse','candidate_mse','mosaic_mse']].mean())
        print(c.groupby(['method','design']).reads.median())
        spline=read('spline_study', 720, ['site','method','repeat','design'])
        print(spline.groupby(['method','design']).accepted.sum())
        bad = ((a.targeted_accept | a.uniform_accept) & (a.true_delta > 0)).sum()
        bad += (spl.accepted & (spl.delta>0)).sum()
        bad += b.harmful_region_accepted.sum() + (c.accepted & (c.candidate_mse>c.reference_mse)).sum()
        bad += spline.harmful_accept.sum()
    print('Observed violations among certified decisions or groups:', bad)


def main():
    if sys.argv[1:] == ['--check']:
        check(ROOT / 'validation')
        return
    cache = ROOT / 'data_cache'
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               CML_DATA=str(cache), NOHARM_DATA=str(cache), PYTHONPATH=str(ROOT / 'src'))
    subprocess.run([sys.executable,'-m','pytest','-q'], cwd=ROOT, env=env, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        run = Path(tmp)
        for sub in ('src','experiments'):
            shutil.copytree(ROOT / sub, run / sub)
        out = run / 'results'
        out.mkdir()
        for name in SCRIPTS:
            subprocess.run([sys.executable, f'experiments/{name}.py'], cwd=run, env=env, check=True)
        info = manifest(cache)
        (out / 'inputs.json').write_text(json.dumps(info, indent=2))
        dest = Path(tempfile.mkdtemp(prefix='rerun_', dir=ROOT))
        shutil.copytree(out, dest, dirs_exist_ok=True)
        print('Results saved in', dest)
        if info['sha256'] != json.loads((ROOT / 'validation/inputs.json').read_text())['sha256']:
            print('WARNING: input hashes differ from the validation snapshot.')
        check(dest)


if __name__ == '__main__':
    main()
