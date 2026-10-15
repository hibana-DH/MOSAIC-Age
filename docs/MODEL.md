# Model specification

## Response and eligibility

Components are closed to a composition within a method-compatible fractionation
protocol. The primary response is the role-summed balance

```text
z = sqrt(0.5) * ln(P_L / P_S),
```

where `P_L`, `P_I` and `P_S` are the summed labile, intermediate and stable roles.
The bivariate hierarchy requires all three sums to be positive. The two fitted
coordinates are `ln(P_L/P_S)` and `ln(P_I/P_S)`. A component-geometric balance is
retained only as a sensitivity quantity; it is not substituted for the primary
role-summed response.

Eligibility is reconstructed from the frozen component/vector inputs. There are
96 initially eligible longitudinal L/S states; the positive-intermediate-role
requirement leaves 86 states, 22 series and six programs in the joint hierarchy.
The first valid observed state of each series is its anchor. Twenty-two anchors
initialize prediction and are excluded from held-out scoring, leaving 64 states.

## Bivariate hierarchy

`mosaic_age/primary/run_bayesian.py` contains the complete stochastic graph.
For each ALR coordinate the expected value contains a common intercept,
analyte and method effects, a program intercept, and a common plus program
slope multiplying `log(1 + absolute calendar day)`.

The priors are:

| Quantity | Prior |
| --- | --- |
| Shared intercept | Normal(0, 1) |
| Shared slope | Normal(0, 0.5) |
| Analyte and method standard deviations | HalfNormal(0.5) |
| Standardized analyte and method effects | Normal(0, 1) |
| Program intercept | Normal(0, 0.5) |
| Program slope | Normal(0, 0.25) |
| Residual correlation | LKJ, eta = 2 |
| Residual standard deviations | HalfNormal(1) |

The bivariate logistic-normal log likelihood uses weights
`N / (G * n_program)` so that each training program has equal total weight.
Training-program anchors are observations in the fitting likelihood.
The held-out program, including its anchors, is absent from fitting.

Each of the six outer folds refits the full hierarchy. Scoring uses measured
anchors from the held-out program. A seventh fit on all six development programs
provides the fixed runtime parameters for external applications.

## Fixed-anchor prediction

For an observed balance `z0` at absolute day `t0`, the primary point prediction is

```text
z_pred(t | z0, t0) =
    z0 + sqrt(0.5) * mean(beta_ALR) * [log(1+t) - log(1+t0)].
```

The prediction interface takes the anchor and requested time; it does not accept
future outcomes, exposure corrections or fitted effects from an external program.

The released primary interval is the 5th–95th percentile of 4,000 draws:

```text
z0 + sqrt(0.5) * [
    Normal(mean(beta_ALR), sd(beta_ALR)) * elapsed_log_time
    + Normal(0, mean(sigma_ALR))
].
```

Draw seeds depend on the global seed, interval policy and stable sample identifier.
The policy is a posterior-summary approximation, not the full joint posterior
predictive distribution. At zero elapsed time its point increment is zero but
the residual interval remains. Anchor rows are not used as evidence of accuracy.

The optional new-program policy samples paired saved slope/residual coordinates
and adds a Normal(0, 0.25) slope, using 8,000 draws. It does not fully condition
program random effects on the measured anchor. Anchor measurement error is
not propagated by either policy.

## Auxiliary M0–M3 comparison

The auxiliary analysis uses a common population of 62 primary-compatible states
from four development programs: 17 measured anchors and 45 scored observations.
It is separate from the six-program Bayesian hierarchy.

Every outer fold holds out one complete program. The time increment is
`exp(-k*t0) - exp(-k*t)`. A grid of 80 rates from `10^-4` to `1` selects `k` using
training-only M0 residual variance. The design includes:

| Model | Predictors multiplying the time increment |
| --- | --- |
| M0 | Shared time coefficient |
| M1 | M0 plus log-loading × standardized log-loading |
| M2 | M1 plus log-loading × standardized pH |
| M3 | M2 plus log-loading × squared standardized log-loading |

Here log-loading is `log(1 + nominal metal loading in mg/kg)`. Centering uses the
training median and scaling uses `1.4826 × MAD`, with the documented standard
deviation fallback. The penalty is 0.1 for the time coefficient and 1 for each
added coefficient. Each training program has total weight one. The interval uses
the training residual variance; M3 also includes the residual program-slope
variance. All 62 source states have pH, including N25_010 initial sandy-loam
pH 7.60 measured in saturated paste.

`auxiliary/verify_models.py` reconstructs the normal equations, predictions,
intervals, training-only scales and paired program resampling independently of
the fitter.

## Evaluation and sensitivities

Program-macro metrics give equal weight to complete experimental programs.
Pooled and series-macro metrics are reported separately. Program resampling
retains multiplicity when the same program is sampled more than once.

The supplied sensitivity fitting code covers carbonate-role reassignment,
exclusion of the author-time marginal-mean source, and leave-one-metal-out
evaluation that excludes every program containing the test metal. The numerical
evaluation also includes multiple interval levels, assumed ND-bound scenarios
and paired wetland endpoint contrasts. No unreported assay LOD or measurement
variance is inferred.

The two Tang papers contribute one conservative research family, with five Cd
and five As endpoints. The 120 d updated prediction uses the measured 60 d anchor;
day-60 persistence is scored as a separate comparator. Paired resampling preserves
Cu and Zn together within each of four concentration blocks. This is a
within-program descriptive assessment, not a between-wetland confidence interval.

## Separate multidomain scalar baseline

`mosaic_age/multidomain/` contains the empirical-Bayes scalar baseline underlying
the SI's domain-specific retrospective and prospective evaluations. It estimates
series slopes and shrinks them toward domain/analyte centers, keeping incompatible
responses separate. Its 1,690 evaluated response records from 35 programs are not
the 1,690 component records used to construct candidate P1 compositions.

The baseline is refitted after holding out each complete evaluation program.
Prospective scoring excludes 186 records normalized to a future endpoint and
301 known initial-reference inputs. The minimum training support is two programs
per relevant domain; unsupported initial-inventory B2 predictions are reported
as failures. Native-scale error families are never pooled across domains.
