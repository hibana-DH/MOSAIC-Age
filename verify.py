"""Check numerical reproduction, source separation and published model identities."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
from mosaic_age import predict, role_balance

ROOT = Path(__file__).resolve().parent
PRIMARY = ROOT / "mosaic_age/primary/outputs/bayesian"
CHECKS = []


def check(name, passed, detail=None):
    CHECKS.append({"check": name, "passed": bool(passed), "detail": detail})
    if not passed:
        raise AssertionError(name + (": " + str(detail) if detail else ""))


def csv_equivalent(left, right):
    a, b = pd.read_csv(left), pd.read_csv(right)
    if a.shape != b.shape or list(a.columns) != list(b.columns):
        return False
    for c in a:
        x, y = a[c], b[c]
        if not x.isna().equals(y.isna()):
            return False
        if pd.api.types.is_numeric_dtype(x) and pd.api.types.is_numeric_dtype(y):
            if not np.allclose(x, y, rtol=1e-11, atol=1e-11, equal_nan=True):
                return False
        elif not x.fillna("<NA>").equals(y.fillna("<NA>")):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true",
                        help="Check identities and data separation without requiring release estimates.")
    args = parser.parse_args()
    manifest_path = ROOT / "release_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text("utf-8"))
        immutable = [r for r in manifest["files"] if r["role"] == "immutable"]
        mismatches = [r["path"] for r in immutable
                      if not (ROOT / r["path"]).is_file()
                      or hashlib.sha256((ROOT / r["path"]).read_bytes()).hexdigest() != r["sha256"]]
        check("Released code, reference and input checksums", not mismatches, mismatches)
    s = pd.read_csv(PRIMARY / "eligible_role_summed_states.csv")
    check("Primary population: 86 states, 22 series, 6 programs",
          len(s) == 86 and s.series_id.nunique() == 22 and s.cluster_id.nunique() == 6)
    check("Primary scoring excludes 22 measured anchors", s.is_anchor.sum() == 22)
    fit_summary = json.loads((PRIMARY / "analysis_summary.json").read_text("utf-8"))
    check("Primary convergence criteria pass for all released fits",
          fit_summary["all_convergence_gates_passed"])
    check("Role-summed response definition",
          np.allclose(s.z_observed, role_balance(s.summed_labile, s.summed_stable),
                      rtol=0, atol=2e-12))
    p = pd.read_csv(PRIMARY / "p1_loco_predictions.csv")
    mainp = p[p.model.eq("hierarchical_p1_summary_runtime")]
    check("Primary predictions: 64 unique post-anchor states",
          len(mainp) == 64 and mainp.vector_id.is_unique and not mainp.is_anchor.any())
    for f in json.loads((PRIMARY / "fold_manifest.json").read_text("utf-8")):
        check(f"Fold {f['fold']}: whole held-out program excluded",
              f["heldout_cluster"] not in f["training_clusters"]
              and not f["test_cluster_in_likelihood"] and not f["test_anchors_in_likelihood"])
        row = mainp[mainp.cluster_id.eq(f["heldout_cluster"])]
        params_path = PRIMARY / f"fold_{f['fold']}/runtime_parameters.json"
        pp, lo, hi = predict(row.time_day, row.z0, row.t0, ids=row.vector_id,
                             parameters=params_path, seed=20260919 + f["fold"] - 1)
        check(f"Fold {f['fold']}: prediction and interval regeneration",
              np.allclose(pp, row.z_predicted, atol=1e-12, rtol=0)
              and np.allclose(lo, row.pi90_lower, atol=1e-12, rtol=0)
              and np.allclose(hi, row.pi90_upper, atol=1e-12, rtol=0))
    hold = pd.read_csv(ROOT / "mosaic_age/holdout/outputs/holdout_revised_predictions.csv")
    h = hold[hold.model.eq("hierarchical_p1_summary_runtime")]
    check("Holdout: 92 post-anchor states, 32 series, 2 programs",
          len(h) == 92 and h.series_id.nunique() == 32 and h.cluster.nunique() == 2)
    check("No primary/holdout program overlap", not set(s.cluster_id) & set(h.cluster))
    hcheck = json.loads((ROOT / "mosaic_age/holdout/outputs/holdout_analysis_summary.json").read_text("utf-8"))
    check("Future outcomes cannot affect holdout predictions",
          hcheck["future_outcome_permutation_leaves_predictions_exactly_unchanged"])
    aux = pd.read_csv(ROOT / "mosaic_age/auxiliary/inputs/compatible_P1_states_and_exposure.csv")
    check("Auxiliary: 62 pH values, 17 anchors, 45 scored states",
          len(aux) == 62 and aux.pH.notna().sum() == 62 and aux.is_anchor.sum() == 17)
    n25 = aux[aux.cluster_id.str.startswith("N25")]
    check("N25_010: 24 sandy-loam states use pH 7.60",
          len(n25) == 24 and n25.pH.eq(7.60).all()
          and n25.pH_definition.eq("initial sandy-loam soil pH measured in saturated paste").all())
    auxcheck = json.loads((ROOT / "mosaic_age/auxiliary/outputs/independent_verification.json").read_text("utf-8"))
    check("Independent auxiliary coefficient/interval/bootstrap checks", auxcheck["status"] == "PASS")
    add = pd.read_csv(ROOT / "mosaic_age/evaluation/outputs/additional_family_predictions.csv")
    check("Additional Cd/As: ten endpoints in one research family",
          len(add) == 10 and add.cluster_id.nunique() == 1
          and set(add.metal) == {"Cd", "As"})
    components = pd.read_csv(ROOT / "mosaic_age/evaluation/inputs/additional_Tang_family_source_components.csv")
    sums = components.groupby(["vector_id", "L_I_S_role"]).value_mg_kg.sum().unstack()
    all_add = pd.read_csv(ROOT / "mosaic_age/evaluation/inputs/additional_Tang_family_states.csv")
    source_z = role_balance(sums.loc[all_add.vector_id, "labile"],
                            sums.loc[all_add.vector_id, "stable"])
    check("Additional Cd/As balances reconstruct from source component cells",
          np.allclose(source_z, all_add.z_observed, atol=1e-12, rtol=0))
    wet_source = pd.read_csv(ROOT / "mosaic_age/primary/inputs/wetland_40_states.csv")
    check("Forty wetland balances reconstruct from measured role totals",
          len(wet_source) == 40 and np.allclose(
              role_balance(wet_source.labile_mg_kg, wet_source.stable_mg_kg),
              wet_source.observed_model_scale, atol=1e-12, rtol=0))
    wet = pd.read_csv(PRIMARY / "wetland_120d_primary_predictions.csv")
    expected_direct, _, _ = predict(120., wet.baseline_value, 0., ids=wet.series_id + "|direct120")
    expected_seq, _, _ = predict(120., wet.observed_60d, 60., ids=wet.series_id + "|seq120")
    check("Eight wetland endpoints use the declared direct and updated anchors",
          len(wet) == 8 and np.allclose(expected_direct, wet.direct_120d, atol=1e-12)
          and np.allclose(expected_seq, wet.sequential_120d, atol=1e-12))
    check("Persistence uses the measured day-60 value",
          np.array_equal(wet.persistence_120d, wet.observed_60d))
    multidomain = ROOT / "mosaic_age/multidomain/outputs"
    m = json.loads((multidomain / "analysis_summary.json").read_text("utf-8"))
    check("Multidomain archive: 1,690 records and 35 programs",
          m["archived_evaluation_records"] == 1690 and m["archived_evaluation_clusters"] == 35)
    check("Scalar archived predictions reconstruct within 1e-9",
          m["reconstruction_matches_at_1e_9"])
    check("Multidomain prospective scope excludes future normalization and known anchors",
          m["future_endpoint_shape_records_retrospective_only"] == 186
          and m["initial_reference_input_records"] == 301
          and m["prospective_predicted_rows"] == 1156)
    for f in json.loads((multidomain / "fold_manifest.json").read_text("utf-8")):
        check(f"Scalar fold {f['fold']}: whole held-out program excluded",
              f["heldout_cluster"] not in f["training_cluster_ids"])
    if not args.refit:
        mapping = {
            "primary": PRIMARY,
            "auxiliary": ROOT / "mosaic_age/auxiliary/outputs",
            "evaluation": ROOT / "mosaic_age/evaluation/outputs",
            "multidomain": multidomain,
        }
        for group, dest in mapping.items():
            for source in sorted((ROOT / "reference" / group).glob("*.csv")):
                check("Released numerical table: " + group + "/" + source.name,
                      csv_equivalent(source, dest / source.name))
        frozen = json.loads((ROOT / "reference/auxiliary/fold_fits.json").read_text("utf-8"))
        current = json.loads((ROOT / "mosaic_age/auxiliary/outputs/fold_fits.json").read_text("utf-8"))
        for a, b in zip(frozen, current):
            check("Released auxiliary coefficients: " + a["holdout_cluster"] + "/" + a["model"],
                  a.keys() == b.keys() and a["coefficient_names"] == b["coefficient_names"]
                  and np.allclose(a["coefficients"], b["coefficients"], atol=1e-11, rtol=1e-11))
    report = {
        "status": "PASS", "verification_mode": "refit" if args.refit else "release",
        "checks": CHECKS, "checks_passed": len(CHECKS),
        "environment": {"python": sys.version.split()[0],
                        "numpy": np.__version__, "pandas": pd.__version__},
        "full_bayesian_refit_performed_by_this_command": False,
    }
    output = ROOT / "results/verification.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), "utf-8")
    print(f"PASS: {len(CHECKS)} numerical and separation checks.")


if __name__ == "__main__":
    main()
