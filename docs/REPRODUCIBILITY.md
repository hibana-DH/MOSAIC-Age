# Reproduction and refitting

## Two workflows

`python reproduce.py`:

It first refits the deterministic multidomain scalar baseline and checks its
prospective scoring boundaries. The P1 workflow then:

1. Rebuilds candidate eligibility from the supplied development tables.
2. Applies the positive L/I/S requirement and regenerates all primary held-out,
   60 d and 120 d predictions using released parameters.
3. Reconstructs external states and generates predictions before merging their
   future outcomes for scoring.
4. Re-estimates M0–M3 from the supplied 62-state auxiliary input.
5. Recomputes the evaluation, calibration, ND scenarios and paired diagnostics.
6. Runs independent auxiliary calculations and compares released numerical tables.

This workflow does not read posterior NetCDF files, fit the primary Bayesian hierarchy,
access a network service or generate figures.

`python refit.py --fresh --sensitivities`:

1. Preserves any existing primary and sensitivity posterior caches under new names.
   The deterministic multidomain baseline is recalculated independently.
2. Rebuilds eligibility and samples the complete primary hierarchy.
3. Regenerates runtime parameters, predictions and external assessments.
4. Refits all supplied sensitivity cases.
5. Re-estimates M0–M3 and recomputes the numerical evaluations.
6. Checks data separation and numerical identities, allowing fresh estimates to differ.

Run the latter workflow in a separate copy so the reference reproduction remains
available. The original `reference/` files are never overwritten by either workflow.

## Environment

`requirements.txt` specifies the lightweight NumPy/pandas environment.
`requirements-refit.txt` records the versions used for the source Bayesian fits.
Sampling uses PyMC, nutpie, ArviZ and NetCDF support. `verification_environment.json`
records the environments actually exercised for this distribution.

## Verification

The numerical comparison uses absolute and relative tolerances of `1e-11` for
CSV floating-point values. Row and column structure, missing-value locations,
text labels and flags must agree. The independent auxiliary verification also
checks source IDs, pH definitions, held-out-program exclusion, anchor handling,
normal equations and resampling intervals.

The public API tests check invariance to a common unit rescaling of L/S totals,
composition of direct/sequential point increments, interval reproducibility under
row reordering, and rejection of nonfinite inputs or invalid calendar times.

`results/verification.json` records what a particular run checked. A passing
fixed-parameter reproduction does not establish that a fresh full Bayesian refit
was run. The preparation of this distribution preserves the source graph and
priors; any limited sampling smoke test is reported separately from full fitting.

## Uploading the repository

The directory containing this README is the GitHub repository root. Upload its
contents, including the `.github` directory and dotfiles. The supplied ZIP is
an archive of the same tree; extract it before uploading the files.

After publishing, create a versioned release using tag `v1.3.0`. If a permanent
software DOI is obtained, record the real identifier in `CITATION.cff` and in the
article's availability statement and reviewer response. This distribution does
not invent a repository URL, release record or DOI.
