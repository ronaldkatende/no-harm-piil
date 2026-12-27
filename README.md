# No-Harm 1.1.0: residuals propose, sensors decide

**May a new reconstruction replace the trusted one?** Audit sensors are placed where
the two disagree, and the candidate is accepted only with a finite-sample
certificate that its mean squared error meets the stated tolerance (exact ties are safe). No assumption on the PDE, the
training data or how the candidate was built.

> **Correction to v0.1.** A smaller residual radius does not guarantee smaller
> error (`docs/THEORY.md`, Theorem 1), and the v0.1 numbers should not be quoted.
> The v0.1 "physics-filtered" candidates were Gaussian filters that solved no PDE,
> its score used quantities that depend on the hidden truth, the set of eligible
> candidates was restricted by hand, and one summary text file disagreed with the
> result tables. The old heuristic functions remain importable and are marked as
> legacy.

## [Real-data validation](validation/README.md)

The targeted audit accepted 24 of 42 improvements in 576 sea temperature comparisons. None of the accepted fields had higher error. A separate test used 21,637 recorded humidity values.

From the repository root, run the tests and real-data experiments with one command.

    python -m pip install -e ".[dev,experiments]" && python validate.py

Each run writes a separate rerun folder. To check the saved tables without refitting, run python validate.py --check. The main benchmark results follow below.

## New in 1.1.0

Three spline reconstructions are tested against linear interpolation on recorded airport humidity. The module rejects malformed masks and readings, treats equal clipped fields explicitly, and preserves reference values outside eligible regions.

## Results
320 decisions on five PDE benchmarks:

| Rule | Accepted | Worse, yet accepted | Better ones found |
|---|---|---|---|
| Residual score | 160 | 37 | 77% |
| Mean over 200 sensors | 150 | 15 | 84% |
| Certificate, uniform sensors | 30 | 0 | 19% |
| Certificate, targeted sensors | 151 | 0 | 94% |

**The fairer comparison.** A plain average over readings placed by the same
targeted design is strong: with 1,000 readings it accepted 1 worse field and found
100% of the better ones (with 3,000: 3 and 99%). So targeting supplies most of the
practical gain; the certificate supplies the guarantee, and costs some power. With
the margin set at the truth, the plain average accepts about 50% of the time and
the certificate under 2%. See `results/fair_baselines.csv`.

576 decisions on sea surface temperature (2010-2021): the 200-sensor mean accepted
55, of which 23 were worse; the targeted certificate accepted 24, none worse, and
found 57% of the better ones. Given 3,000 readings, the plain average still
accepted 5 worse fields (uniform) or 2 (targeted), and found 91% or 86%. The four-region certified mosaic had lower error
(0.150 K²) than interpolation (0.162) or the learned field (0.176).

On the PDE benchmarks, the median was about 220 per certification, up to about 2,100, and
rejections spend the whole budget (3,000). Each certificate is at 5% on its own.

## Run
    python -m pip install -e ".[dev,experiments]"
    python -m pytest -q
    python experiments/run_pde.py fit --seeds 1 2     # about 15 minutes on 2 CPU cores
    python experiments/run_pde.py decide
    python experiments/run_climate.py
    python experiments/calibration.py
    python experiments/fair_baselines.py
    python experiments/figures.py

Data download on first use to `data_cache/` (set `NOHARM_DATA` to move it). The
refit on another machine may differ slightly in solver round-off.

## Your own data
    python -m noharm_piil lock --fields fields.csv --low L --high H --noise E --out lock
    python -m noharm_piil certify --lock lock

Read `docs/VALIDATION_PROTOCOL.md`. Proofs: `docs/THEORY.md`. Novelty and prior
work, including arXiv:2606.07153: `docs/RELATED_WORK.md`.
