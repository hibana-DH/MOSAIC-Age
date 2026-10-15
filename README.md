# MOSAIC-Age

Numerical algorithms for *MOSAIC-Age: Initial Binding States and Shared Ageing
Trajectories Establish a Method-Compatible Predictive Baseline for Soil Metal
Ageing*.

Version 1.3.0 contains the final six-program P1 model, fixed-anchor prediction,
external assessment, prespecified sensitivity analyses, and the corrected
four-program M0–M3 comparison. The separate multidomain scalar baseline reported
in the SI is also included. The repository supplies the inputs and released parameter
draws needed for numerical reproduction. Plotting code, figures, manuscript
files and document-production tools are excluded.

## Quick start

Python 3.12 is the reference environment. Run these commands from this directory
after cloning or extracting the repository into a writable location:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce.py
python -m unittest discover -s tests
```

`reproduce.py` uses NumPy and pandas, requires no network access after installation,
and does not sample a new Bayesian fit. It rebuilds eligibility, regenerates
predictions and intervals from the released draws, refits the auxiliary ridge
models and deterministic scalar baselines, and recomputes evaluation metrics
and resampling intervals. Logs and
the verification report are written to `results/`.

## Predict from measured anchors

```bash
python predict.py --input examples/anchors.csv --output results/predictions.csv
```

Required columns are `id`, `time_day`, `anchor_time_day`, and `anchor_balance`.
Times are absolute calendar days. The balance is dimensionless:

```text
anchor_balance = sqrt(0.5) * ln(labile_role_total / stable_role_total)
```

Role totals must use commensurate units and a method-compatible role mapping.
For a prediction updated with a measured day-60 state, use `anchor_time_day=60`
and the measured day-60 balance. The example inputs are illustrative, not new
experimental observations.

The Python interface is:

```python
from mosaic_age import predict, role_balance

z0 = role_balance(labile=2.0, stable=8.0)
point, lower90, upper90 = predict(
    times=[60, 120],
    anchors=[z0, z0],
    anchor_times=[0, 0],
    ids=["sample_at_60", "sample_at_120"],
)
```

The primary interval policy uses 4,000 posterior-summary Normal draws. The optional
`--interval new_program` policy adds the specified new-program random-slope
sensitivity. Neither policy propagates uncertainty in the measured anchor.
At the anchor time the point estimate equals the measured anchor, while the
runtime interval retains its residual term; anchor rows are excluded from scoring.

## Refit from development inputs

Use a separate working copy or environment for refitting:

```bash
python -m pip install -r requirements-refit.txt
python refit.py --fresh --dry-run
python refit.py --fresh --sensitivities
```

The primary hierarchy is fitted in six leave-one-program-out folds and one full
development fit. The full run uses four chains, 2,000 retained draws per chain
and 1,000 tuning iterations. The optional sensitivities refit the mapping,
quality-restricted and metal-transfer cases. Existing posterior caches are
preserved when `--fresh` is supplied; matching caches may otherwise be reused.

Posterior NetCDF files are generated locally and are not included in this
distribution. The released numerical parameter draws are sufficient for fixed-fit
prediction and interval reproduction. Fresh sampling can change estimates and
diagnostics. `verify.py --refit` checks definitions and data separation without
requiring new estimates to equal the released reference.

`reproduce.py` retains the released sensitivity prediction tables.
Use `refit.py --fresh --sensitivities` to refresh those fitted cases as well.
The fixed `reference/` directory always identifies the released results.

## Numerical checks

The auxiliary M0–M3 analysis uses 62 states in four programs, including 17 measured
anchors and 45 scored states. All 62 states have source-reported pH. The 24 N25_010
states correspond to sandy-loam Table 6 outcomes and initial saturated-paste
pH 7.60. The program-macro RMSE values round to:

| Model | RMSE |
| --- | ---: |
| M0 | 1.482 |
| M1 | 1.661 |
| M2 | 1.595 |
| M3 | 1.879 |

These auxiliary models are distinct from the primary Bayesian P1 model.
Their four programs are a subset of the six primary development programs.

## Repository contents

| Path | Purpose |
| --- | --- |
| `mosaic_age/api.py` | Public prediction and role-balance interface |
| `mosaic_age/primary/` | Eligibility, hierarchy, runtime and program-level validation |
| `mosaic_age/holdout/` | Separate reconstruction and scoring of two external programs |
| `mosaic_age/auxiliary/` | M0–M3 fitting and independent numerical checks |
| `mosaic_age/evaluation/` | Calibration, additional Cd/As endpoints and sensitivities |
| `mosaic_age/multidomain/` | Separate native-scale scalar baseline and prospective-scope checks |
| `mosaic_age/wetland/data/` | Numerical inputs for the documented saturating-reference sensitivity |
| `reference/` | Released numerical targets for verification |
| `docs/` | Model specification, input dictionary and provenance |
| `tests/` | Scientific invariants of the public interface |
| `reproduce.py`, `refit.py`, `predict.py`, `verify.py` | Command-line entry points |

See [model details](docs/MODEL.md), [data provenance](docs/DATA.md),
[reproduction notes](docs/REPRODUCIBILITY.md) and the
[Chinese guide](README_zh.md).

## Scope and interpretation

The P1 balance describes relative mobility/activity within a compatible
fractionation method. A higher predicted balance is not, by itself, a higher
total metal concentration, calibrated ecological risk or remediation priority.
The wetland endpoints come from one experimental program. Two-program holdout
resampling and within-wetland paired resampling are descriptive assessments.
Different source pH measurement definitions constrain interpretation of the
auxiliary pH coefficient.

## Licence and citation

The software retains the [MIT licence](LICENSE) from the original MOSAIC-Age
distribution, including its copyright notice. The licence does not change the
rights attached to third-party source publications. Bibliographic and numerical
provenance are described in `docs/DATA.md`; publisher full texts are not included.

Use `CITATION.cff` to cite this software and cite the associated article when its
publication details become available. No repository URL or software DOI is
asserted in this local release.
