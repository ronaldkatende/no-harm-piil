# Validating on your own real data

Fix before any audit reading: the two reconstructions, the eligible region,
physical bounds, a hard noise bound, epsilon, alpha, regions, reading budget.

## You can still choose where to measure (best)
1. fields.csv: id, candidate, reference (one row per point you could measure).
2. python -m noharm_piil lock --fields fields.csv --low L --high H --noise E --out lock
3. python -m noharm_piil certify --lock lock --out next.json
4. Measure the listed locations, in order, into readings.csv (draw,value). A
   location listed twice needs two separate readings. Repeat until the status is
   CERTIFIED or NOT_CERTIFIED_BUDGET_SPENT.

## You only have data already collected
Use noharm_piil.audit.certify_holdout. The held-out locations must be a random
sample (not hand-picked, not used to build either field) and you must fix
max_change in advance. It is much less powerful than choosing sensors.
Readings from a few fixed stations over time are NOT random locations: the result
would not support a claim about the whole field.

## Report
Every decision, readings used, and failures. Where you have dense ground truth
(lab rig, simulation), also report the true difference so calibration is visible.
