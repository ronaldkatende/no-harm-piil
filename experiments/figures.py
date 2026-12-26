"""Figures from the saved result tables."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
(ROOT / 'figures').mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 170})
RULES = [('residual_rule', 'Residual score'), ('point_rule', '200-sensor average'),
         ('uniform_accept', 'Certificate, uniform'), ('targeted_accept', 'Certificate, targeted')]


def bars(df, rules, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    names = [n for _, n in rules]
    harm = [int((df[r].astype(bool) & df.harmful).sum()) for r, _ in rules]
    found = [100 * df[r].astype(bool)[~df.harmful].mean() for r, _ in rules]
    ax[0].barh(names, harm, color='#b2432f')
    ax[0].set_title('Worse candidates accepted (count)')
    ax[1].barh(names, found, color='#2f6c8f')
    ax[1].set_title('Better candidates found (%)')
    for a, vals in zip(ax, (harm, found)):
        a.bar_label(a.containers[0], labels=[f'{v:.0f}' for v in vals], padding=3)
        a.margins(x=.15)
    ax[0].invert_yaxis()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(ROOT / 'figures' / path)
    plt.close(fig)


pde = pd.read_csv(ROOT / 'results' / 'pde_decisions.csv')
bars(pde, RULES, 'pde_rules.png', f'PDE benchmarks, {len(pde)} decisions')
cl = pd.read_csv(ROOT / 'results' / 'climate_decisions.csv')
bars(cl, RULES[1:], 'climate_rules.png', f'Sea surface temperature 2010-2021, {len(cl)} decisions')

fig, ax = plt.subplots(figsize=(6.4, 4))
for dataset, g in pde.groupby('dataset'):
    ax.scatter(g.true_delta / g.reference_mse, np.where(g.targeted_accept, g.targeted_reads, 4000),
               s=14, alpha=.7, label=dataset)
ax.set_xscale('symlog', linthresh=.1)
ax.set_yscale('log')
ax.axvline(0, color='k', lw=.8)
ax.axhline(4000, color='grey', lw=.5, ls=':')
ax.set_xlabel('true relative change in squared error (negative = better)')
ax.set_ylabel('sensor readings to certify (4000 = not certified)')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig(ROOT / 'figures' / 'reads_vs_gain.png')
plt.close(fig)

m = pd.read_csv(ROOT / 'results' / 'climate_mosaic.csv')
year = 2010 + m.month // 12
fig, ax = plt.subplots(figsize=(7, 3.4))
for col, label in (('reference_mse', 'interpolation'), ('candidate_mse', 'learned reconstruction'),
                   ('mosaic_mse', 'certified mosaic')):
    ax.plot(sorted(year.unique()), m.groupby(year)[col].mean(), marker='o', label=label)
ax.set_ylabel('mean squared error (K²)')
ax.legend()
fig.tight_layout()
fig.savefig(ROOT / 'figures' / 'climate_mosaic.png')
