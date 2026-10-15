# Inputs, units and provenance

The distribution contains the numerical inputs required by the algorithms.
It does not contain publisher PDFs, spectra, figures, manuscript files or
author-machine working directories. Bibliographic identifiers and source
locators in the CSV files connect reused numerical observations to their sources.
The software licence does not relicense those source publications.

## Selection of supporting data

Only numerical inputs used by the distributed algorithms, source mappings,
released prediction parameters and numerical verification targets are included.
The P1 input retains all 341 candidate vectors and their 1,690 component records:
these allow the eligibility exclusions to be reconstructed, rather than exposing
only the 86 accepted training states. The separate scalar baseline retains its
5,647 training records and 1,690 evaluation-record identifiers because both are
needed to refit and verify the SI analysis. These two sets of 1,690 records have
different statistical meanings and must not be combined.

The wetland inputs contain the 200 measured fraction values for 40 states and
the eight measured day-120 endpoint balances. The additional Cd/As family
includes its source component cells as well as the derived states. The
four-program auxiliary input includes all 62 observed states, their source
identifiers, loading definitions and source-reported pH.

The package is an algorithm-reproduction dataset, not a complete archive of all
measurements mentioned in the article. Process-only pH/DOC observations, FTIR
spectra, microscopy, document drafts, figures and plotting scripts are outside
its scope. The process summaries relevant to interpretation remain in the SI.
Published source documents are identified by DOI and locator rather than
redistributed as full texts.

## Input inventory

| File under `mosaic_age/` | Contents and role |
| --- | --- |
| `primary/inputs/formal_p1_source_components_frozen.csv` | Development-library component observations, source record IDs, DOIs, locators, values and units |
| `primary/inputs/formal_p1_vectors_frozen.csv` | Closed compositions and method-specific role assignments; candidates for eligibility reconstruction |
| `primary/inputs/wetland_40_states.csv` | Forty measured wetland states, including eight day-0 anchors; five fractions in mg/kg |
| `primary/inputs/wetland_120d_observations.csv` | Measured day-0/day-60/day-120 balances |
| `holdout/source_data/holdout_selected_raw.csv` | Source components for the two held-out experimental programs |
| `holdout/source_data/fixed_role_crosswalk.json` | Method-specific component-to-role assignments for those programs |
| `holdout/source_data/formal_registry_for_overlap.csv` | DOI/program registry for checking separation from development |
| `auxiliary/inputs/compatible_P1_states_and_exposure.csv` | Sixty-two compatible states with nominal loading, pH, anchors and source descriptions |
| `auxiliary/inputs/verified_exposure_sources.csv` | Source-paper locators and hashes for the auxiliary exposure definitions |
| `evaluation/inputs/additional_Tang_family_source_components.csv` | Source table cells, fractions, roles and reported uncertainty for the additional Cd/As family |
| `evaluation/inputs/additional_Tang_family_states.csv` | Day-1 anchors and day-120 endpoints for ten metal/soil series |
| `evaluation/inputs/additional_Tang_table_verification.csv` | Source-table correspondence for those observations |
| `evaluation/inputs/N25_010_low_dose_ND_source_table.csv` | Low-dose nondetect source table used only for the assumption-based ND challenge |
| `multidomain/inputs/baseline_training_records.csv` | Formal-library records used to fit separate native-scale scalar baselines |
| `multidomain/inputs/archived_scalar_predictions.csv` | The 1,690-record/35-program scalar evaluation archive, distinct from the P1 component database |

`wetland/data/wetland_120d_endpoints_historical.csv` supplies the same measured
endpoint series to the documented saturating-reference comparison.
The primary log-time predictions are stored separately and are not substituted
by that sensitivity.

## Core variable dictionary

| Field | Meaning / units |
| --- | --- |
| `record_id`, `source_record_id` | Original component identifier |
| `vector_id`, `state_id` | Composition-state identifier |
| `series_id` | Repeated observations on one material/treatment/metal/method series |
| `cluster_id`, `cluster`, `experiment_cluster_id` | Experimental program used for splitting or aggregation |
| `library_role` | Development or external provenance; external outcomes do not enter fitting |
| `source_locator`, `doi` | Source location and bibliographic identifier |
| `source_sha256` | Hash of the source asset used during extraction; the asset itself may not be redistributed |
| `value`, `numeric_value`, `unit`, `unit_original` | Source measurement and its stated unit |
| `closed_fractions_json` | Positive within-method closed component proportions |
| `roles_json` | Component-to-labile/intermediate/stable mapping |
| `summed_labile`, `summed_intermediate`, `summed_stable` | Dimensionless sums of the mapped component proportions |
| `z_observed`, `observed`, `anchor_balance` | Dimensionless `sqrt(0.5) × ln(L/S)` balance |
| `time_day`, `time`, `time_days` | Absolute calendar days |
| `t0`, `anchor_time`, `anchor_time_day` | Absolute day of the measured anchor |
| `z0`, `anchor` | Measured balance at the anchor time |
| `is_anchor` | True for the first valid observed state of the series |
| `nominal_metal_mg_kg` | Nominal metal loading in mg/kg; auxiliary comparison only |
| `pH`, `pH_definition` | Source-reported pH and measurement convention |
| `nominal_input_mg_L` | Wetland feed-treatment label in mg/L; not a soil loading in mg/kg |
| `z_predicted`, `predicted_value`, `predicted` | Model prediction in dimensionless balance units |
| `pi90_lower`, `pi90_upper`, `lower90`, `upper90` | Nominal 90% interval bounds in balance units |
| `train_iqr` | Response IQR determined only from the outer training programs |

Blank CSV cells indicate unavailable values. `NaN` may occur in derived numerical
summaries where a metric, such as Spearman correlation for a constant group, is
not estimable. Source ND entries are not silently converted to zero.

## Source-specific safeguards

- N25_010 Table 6 corresponds to sandy loam, with initial pH 7.60 in Table 1;
  the pH method is saturated paste. The 24 matching states retain this definition.
- The BP005 auxiliary series starts at day 7. Its anchor time is retained in
  the time increment.
- Distinct external soil materials remain separate series. A missing study-unit
  label does not justify pooling their values as replicates.
- The added Cd/As papers are Tang et al., Environment International 32 (2006)
  682–689, DOI `10.1016/j.envint.2006.03.003`, and Tang et al., Chemosphere 66
  (2007) 1183–1190, DOI `10.1016/j.chemosphere.2006.07.096`.
  Their shared research-family treatment is retained.
- The measured wetland feed concentrations in mg/L are not converted into
  nominal soil loadings in mg/kg.

## Released parameters and result checks

`primary/outputs/bayesian/frozen_runtime_parameters.json` contains the full-fit
prediction parameters and the paired scalar posterior coordinates used by the
interval sensitivity. Each `fold_*/runtime_parameters.json` contains the
corresponding held-out-fold coordinates. These are numerical parameter extracts
from the fitted posterior, not newly sampled parameters.

The `reference/` tables are immutable numerical targets from the final analysis.
`reproduce.py` writes regenerated tables into the module `outputs/` directories
and checks agreement with those targets. Input checksums are listed in
`release_manifest.json`.

The pre-existing files retained under `outputs/` are limited to saved primary
parameters and fit diagnostics, source-quality classifications, and released
sensitivity predictions with their fit manifests. All other result tables are
generated by the supplied commands. Full posterior NetCDF archives and
bootstrap draw-by-draw tables are omitted from the download.

The main model definition, evaluation populations and numerical interpretation
correspond to the final main text and SI. The auxiliary calculations support
Tables S6, S15 and S19; the released primary parameters and state-level numerical
outputs support the SI's numerical-detail tables. No file in this repository is
needed to interpret the prose of the submitted main text and SI.
