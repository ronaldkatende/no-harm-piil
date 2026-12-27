"""Boundary check using actual PCHIP and linear field differences.

The true full-field difference sets the null margin for this diagnostic only.
A second implementation evaluates the betting products in vectorized form.
"""
from pathlib import Path
from importlib.metadata import distribution
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from noharm_piil.audit import certify_field

def main():
    df=pd.read_csv(distribution('nycflights13').locate_file('nycflights13/data/weather.csv'),parse_dates=['time_hour'])
    rows=[]; f=np.array([.01,.02,.05,.1,.2,.3,.45,.6,.75,.9])
    B=1500; REPS=500
    for si,(site,g) in enumerate(df.groupby('origin')):
        u0=g.set_index('time_hour').humid.sort_index().asfreq('h')
        a=u0.where(u0.index.hour%6==0); k=a.notna().to_numpy()
        mask=(u0.index.hour%6!=0)&u0.notna()&a.ffill(limit=5).notna()&a.bfill(limit=5).notna()
        x=np.arange(len(a)); t=x[mask]; u=u0[mask].to_numpy()
        b=np.interp(t,x[k],a[k]); c=np.clip(PchipInterpolator(x[k],a[k])(t),0,100)
        d=c-b; A=d*(c+b-2*u); eps=A.mean()
        h=2*np.maximum((c+b)/2,100-(c+b)/2)
        for design in ('targeted','uniform'):
            w=np.abs(d)*h; q=w/w.sum() if design=='targeted' else np.full(len(u),1/len(u))
            scale=np.divide(1.,len(u)*q,where=q>0,out=np.zeros(len(u)))
            V1=A*scale; offset=-np.mean(d*d); V2=offset-2*d*(u-c)*scale
            R1=np.max(w*scale); R2=abs(offset)+np.max(2*np.abs(d)*np.maximum(c,100-c)*scale)
            hits=plain=0
            for start in range(0,REPS,25):
                seeds=[int(np.random.SeedSequence([742,si,r]).generate_state(1)[0]) for r in range(start,start+25)]
                ids=np.array([np.random.default_rng(s).choice(len(u),B,p=q) for s in seeds])
                z1,z2=V1[ids],V2[ids]
                def wealth(z,R):
                    return np.cumprod(1+f*(eps-z[:,:,None])/(R-eps),axis=1).mean(2)
                crossed=((wealth(z1,R1)+wealth(z2,R2))/2>=20).any(1)
                if start==0:
                    for j in range(5):
                        r=certify_field(c,b,lambda i:u[i],bounds=(0.,100.),epsilon=eps,
                                        alpha=.05,max_reads=B,design=design,seed=seeds[j])
                        assert r.accepted==bool(crossed[j])
                hits+=int(crossed.sum());plain+=int((z1.mean(1)<eps).sum())
            rows.append(dict(site=site,design=design,reps=REPS,budget=B,null_margin=eps,
                             false_rejections=hits,plain_rejections=plain,alpha=.05))
    pd.DataFrame(rows).to_csv(ROOT/'results/null_stress.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__=='__main__':main()
