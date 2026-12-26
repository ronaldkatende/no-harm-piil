# Related work

This package builds on established methods: testing by betting and weighted or
finite-population sampling audits (Waudby-Smith and Ramdas; Shekhar et al.),
audits restricted to disagreements (McNemar; arXiv:2609.17560), conformal and
held-out calibration for surrogate models, a-posteriori error bounds under
stability assumptions, and the known fact that a small physics residual need not
imply a small error without stability (De Ryck and Mishra, among others).

The direct predecessor is "No-Harm Physics-Informed Inverse Learning with
Residual-Calibrated Uncertainty" (arXiv:2606.07153). The residual radius in the
v0.1 code released alongside that line of work is not a guarantee of lower error.

What this package adds: a sensor-audit certificate for replacing one
reconstructed field with another, sensor placement by the known disagreement,
region-wise replacement, and a measured comparison with residual scores and plain
averages. This list is not a systematic review.
