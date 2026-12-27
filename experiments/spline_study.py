"""Compare spline reconstructions with linear interpolation of recorded humidity.

Six-hour anchor values are retained. Only complete intervals are scored; spline
coefficients depend exclusively on anchor readings, not the withheld records.
"""
from pathlib import Path
from importlib.metadata import distribution
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline, PchipInterpolator, Akima1DInterpolator
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from noharm_piil.audit import certify_field

BUDGET=3000
REPEATS=30


def main():
    path=distribution('nycflights13').locate_file('nycflights13/data/weather.csv')
    data=pd.read_csv(path,parse_dates=['time_hour'])
    rows=[]; fields=[]
    for site_idx,(site,df) in enumerate(data.groupby('origin')):
        h=df.set_index('time_hour').humid.sort_index().asfreq('h')
        anchors=h.where(h.index.hour%6==0)
        left,right=anchors.ffill(limit=5),anchors.bfill(limit=5)
        mask=(h.index.hour%6!=0)&left.notna()&right.notna()&h.notna()
        x=np.arange(len(h)); known=anchors.notna().to_numpy()
        t=x[mask]; u=h[mask].to_numpy()
        b=np.interp(t,x[known],anchors[known])
        candidates={
            'pchip': PchipInterpolator(x[known],anchors[known])(t),
            'akima': Akima1DInterpolator(x[known],anchors[known])(t),
            'cubic': CubicSpline(x[known],anchors[known])(t),
            'carry_forward':left[mask].to_numpy(),
        }
        mse=lambda z:float(np.mean((z-u)**2))
        for j,(method,raw) in enumerate(candidates.items()):
            c=np.clip(raw,0,100); delta=mse(c)-mse(b)
            d=c-b; mid=(c+b)/2; w=2*np.abs(d)*np.maximum(mid,100-mid)
            q=w/w.sum()
            fields.append(pd.DataFrame(dict(site=site,time=h.index[mask].astype(str),method=method,
                                           target=u,reference=b,candidate=c)))
            for rep in range(REPEATS):
                for design in ('targeted','uniform'):
                    seed=int(np.random.SeedSequence([901,site_idx,j,rep]).generate_state(1)[0])
                    seen=set()
                    def read(k):
                        seen.add(k)
                        return u[k]
                    cert=certify_field(c,b,read,bounds=(0.,100.),noise_bound=0.,
                                       max_reads=BUDGET,alpha=.05,epsilon=0.,seed=seed,design=design)
                    # Same fixed design and budget, no optional stopping for point mean.
                    p=q if design=='targeted' else np.full(len(u),1/len(u))
                    draw=np.random.default_rng(seed).choice(len(u),size=BUDGET,p=p)
                    z=d[draw]*(c[draw]+b[draw]-2*u[draw])/(len(u)*p[draw])
                    rows.append(dict(site=site,method=method,repeat=rep,design=design,n=len(u),
                                     reference_mse=mse(b),candidate_mse=mse(c),delta=delta,
                                     accepted=cert.accepted,reads=cert.reads,unique=len(seen),
                                     p=cert.p_value,mean_accept=z.mean()<0,harmful_accept=cert.accepted and delta>0))
        print(site,flush=True)
    table=pd.DataFrame(rows)
    table.to_csv(ROOT/'results/spline_study.csv',index=False)
    # Store small representative actual field segment for figure generation.
    all_fields=pd.concat(fields)
    all_fields.groupby(['site','method'],sort=False).head(48).to_csv(ROOT/'results/spline_example.csv',index=False)
    print(table.groupby(['site','method','design']).agg(accepted=('accepted','sum'),reads=('reads','median'),delta=('delta','first')).to_string())


if __name__=='__main__':
    main()
