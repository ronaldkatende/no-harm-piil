# Theory

c = candidate field, b = reference field, u = unknown truth on a finite set of
eligible points i = 1..N. Delta = mean (c_i-u_i)^2 - mean (b_i-u_i)^2.
"Harm" means accepting c when Delta > eps. For nonidentical fields we conservatively test H0: Delta >= eps; identical clipped fields are deterministically safe if eps >= 0. All comparisons refer to fields clipped into the supplied physical bounds.

## Theorem 1 (residuals and training sensors cannot certify no-harm)
Let a selection rule (possibly randomised) be any function of: the sensor
locations S and readings, the fields c and b, the PDE and its residuals. Suppose
the admissible class contains u1 != u2 with identical readings on S, with c
strictly better than b under u1 and strictly worse under u2. Then
P(accept | u1) = P(accept | u2). Hence if the rule accepts a harmful c with
probability at most alpha, it accepts the beneficial c with probability at most alpha.
*Proof.* The rule's inputs are identical in the two worlds. ∎
**The hypothesis is met** for the periodic heat equation with unknown initial
condition and finitely many sensors: solutions form an infinite-dimensional space
and vanishing at |S| points is |S| linear conditions, so some solution v != 0
vanishes on S. Take u1 = u + v, u2 = u, b = u, c = u + v. Both truths have zero
residual. See experiments/impossibility.py.
**Scope.** This does not contradict a-posteriori bounds under a conditional
stability estimate: such an estimate excludes pairs like (u1,u2). It shows that
the assumption is necessary, and that a residual-based bound requires a justified stability estimate. The v0.1 radius comparison did not order the actual errors.

## Lemma 2 (noise cancels)
If y = u + e with E[e]=0, independent of c and b, then
E[(c-y)^2 - (b-y)^2] = (c-u)^2 - (b-u)^2. Moreover
(c-y)^2 - (b-y)^2 = d (c + b - 2y) with d = c - b.
So Delta = mean d_i (c_i+b_i-2u_i): zero-disagreement points contribute nothing,
and d is known before any audit reading.

## Theorem 3 (validity of the targeted sensor certificate)
Assume u in [lo,hi], |e| <= eta, fresh zero-mean noise at each reading. Let h_i
bound |c_i+b_i-2y| and draw I with q_i proportional to |d_i| h_i. Then
Z = d_I (c_I+b_I-2y)/(N q_I) has E Z = Delta and |Z| <= R = mean_i |d_i| h_i.
For f in [0,1), W_t = prod_s [1 + f (eps - Z_s)/(R - eps)] is a nonnegative
supermartingale whenever Delta >= eps, so rejecting when max W >= 1/alpha has
probability at most alpha, at any stopping time.
*Proof.* Unbiasedness is importance sampling over the support of d. The factor is
at least 1-f > 0 since Z <= R, with conditional mean <= 1. Ville. ∎
The code averages this process with one using a control variate
(Z' = -mean d^2 - 2 d_I (y - c_I)/(N q_I), same mean, its own bound) and with
several f. A fixed average of e-processes is an e-process; the average is taken of
CURRENT wealth before the running maximum.
*No assumption on the PDE, training data, optimiser, or how c was produced.*

## Proposition 4 (why targeting helps)
Uniform sampling of the N points needs the bound max_i |d_i| h_i; targeting needs
mean_i |d_i| h_i. The ratio max/mean is large when the fields differ only locally.
This compares worst-case ranges, not a proof of smaller sample size in every case;
the experiments measure the latter.

## Theorem 5 (certified mosaic)
Partition the points into regions fixed beforehand and certify each at alpha/R.
Output c on certified regions and b elsewhere. With probability >= 1 - alpha,
every certified region has Delta_g <= 0 (eps = 0; ties permitted), so the mosaic's mean squared
error is at most the reference's. *Proof.* Union bound, then sum region errors. ∎

## Theorem 6 (held-out readings already collected)
If held-out locations are i.i.d. from a distribution P chosen without looking at
the readings, and |c-b| <= M (enforced by clipping c towards b, a label-free
operation), then (c-y)^2-(b-y)^2 is bounded by 2M(hi-lo+eta) and the same test
certifies the clipped candidate's P-weighted error. The bound is conservative.

## Limits
Declared bounds and noise bound are assumptions; violations seen by the code
raise, violations it cannot see void the guarantee silently. A sensor with a fixed
bias changes the target. Audit readings are real measurements with real cost, drawn
with replacement. The draw seed must be chosen after the fields are fixed. The
claim is mean squared error on the eligible points: not maximum error, not physics
fidelity, not other times or domains.
