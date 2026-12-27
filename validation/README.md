# Real-data validation | 26 December 2026

## Sea surface temperature

We fitted the reconstruction on 1970–2009 NOAA ERSSTv5 fields and tested four candidates each month from January 2010 to December 2021. The test used 10,988 ocean cells. Each month, 200 cells supplied the reconstruction and the other 10,788 were eligible for audit. The reference used inverse-distance interpolation.

| Rule | Accepted | Worse than reference | Improvements found out of 42 |
|---|---:|---:|---:|
| Mean over 200 readings | 55 | 23 | 32 |
| Uniform mean, 3,000 readings | 43 | 5 | 38 |
| Targeted mean, 3,000 readings | 38 | 2 | 36 |
| Uniform certificate | 0 | 0 | 0 |
| Targeted certificate | 24 | 0 | 24 |

The targeted certificate missed 18 improvements. It used a median of 1,490.5 readings on accepted cases. All 576 targeted decisions matched the earlier results. The four-region mosaic accepted 120 regional replacements. Mean squared error fell from 0.16153 to 0.15022 K², a 7.0% reduction. The learned field alone averaged 0.17613 K². Each region had its own 3,000-reading budget.

ERSSTv5 is an observation-based analysis. The experiment simulated station placement and added Gaussian noise with standard deviation 0.1 K clipped at ±0.3 K. Test anomalies ranged from −5.85 to 10.39 K within the declared ±12 K range. Cells have equal weight. [Source and protocol](../experiments/run_climate.py) · [All decisions](climate_decisions.csv) · [Monthly mosaics](climate_mosaic.csv)

## Recorded airport humidity

We retained observations at 00, 06, 12 and 18 UTC and held out the intervening hours with both endpoints present. We compared linear interpolation with carrying the last value forward. This tests reconstruction of gaps after both endpoints are available. The target is recorded relative humidity in the 2013 nycflights13 weather table, with no added noise.

| Airport | Held-out hours | Last value MSE | Linear MSE | Median targeted draws | Median uniform draws |
|---|---:|---:|---:|---:|---:|
| Newark | 7,216 | 131.42 | 34.87 | 57.5 | 330.5 |
| JFK | 7,211 | 117.43 | 33.73 | 67 | 420 |
| LaGuardia | 7,210 | 93.61 | 27.97 | 70 | 491.5 |

Errors are in squared percentage points. Each design certified interpolation in all 90 audits and declined the constant 50% control in all 90. The control is deliberately simple. Thirty sampling seeds reuse each airport's records. Draws are with replacement, so the CSV also reports unique hours. Across the 90 interpolation audits, the medians were 66 targeted and 418.5 uniform draws.

Both studies use a zero margin and alpha 0.05 per comparison, with a split across regions for each mosaic. Observing zero harmful acceptances gives no guarantee of zero future errors. These are offline tests. The PDE results in the parent folder come from an earlier run and were outside this rerun.

[Audit code](../experiments/weather.py) · [All 360 audits](weather.csv) · [Versions and input hashes](inputs.json)

## Version 1.1.0: spline comparisons

Linear interpolation is now the reference. Each of Akima, cubic and PCHIP is fitted using only retained six-hourly anchors. [720 audit decisions](spline_study.csv) contain 30 repeated seeds per airport, candidate and design. Targeted certification: 270/270 spline improvements and 0/90 worse carry-forward reconstructions. Uniform: 141/270 improvements and 0/90 carry-forward. Median draws over the 270 spline cases were 475 targeted and 2,926.5 uniform (failures use the budget). The same-budget plain means accepted all spline improvements in this example.

The [null-margin diagnostic](null_stress.csv) uses the PCHIP field for each site. It evaluates 500 paths of 1,500 draws per site and design with an independently implemented vectorized wealth calculation and checks production decisions on the first five paths. The largest rejection rate was 2% at alpha 0.05, compared with about 50% for the plain mean. The full target is used to set the diagnostic margin only. [Example fields](spline_example.csv) are a short recorded series excerpt used in the paper figure.
