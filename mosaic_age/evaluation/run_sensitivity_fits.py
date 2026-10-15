"""Prespecified mapping, quality and metal-transfer sensitivity fits. Run after the packaged primary fits exist.

No held-out, holdout-library or wetland outcome is used for fitting.
The sensitivity rules are described in docs/MODEL.md at the repository root.
"""
from pathlib import Path
import sys, json, os
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
P1 = BASE.parent / "primary"
sys.path.insert(0, str(P1))
os.environ.setdefault("NUMBA_CACHE_DIR", str(BASE / "_runtime_cache/numba"))
os.environ.setdefault("PYTENSOR_FLAGS", "cxx=,compiledir=" + str(BASE / "_runtime_cache/pytensor").replace("\\", "/"))
# The original module parses its CLI at import. Preserve its exact graph/runfit.
cli = sys.argv[:]
sys.argv = [str(P1 / "run_bayesian.py")]
import run_bayesian as fit
sys.argv = cli
from evaluate_bayesian import parameters
from p1_bayesian_runtime import prediction, MAIN
from metrics import metrics
from prepare_inputs import scale_and_strata

OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)
states = pd.read_csv(P1 / "outputs/bayesian/eligible_role_summed_states.csv")
components = pd.read_csv(P1 / "inputs/formal_p1_source_components_frozen.csv").set_index("record_id")
original_predictions = pd.read_csv(P1 / "outputs/bayesian/p1_loco_predictions.csv")
original_predictions = original_predictions[original_predictions.model.eq(MAIN)]
original_folds = json.loads((P1 / "outputs/bayesian/fold_manifest.json").read_text("utf-8"))
carbonate = {"Car", "CB2", "carbonate_bound", "F2_carbonate_bound"}
mapping = states.copy(deep=True)
changed = []
for i, r in mapping.iterrows():
    roles = json.loads(r.roles_json)
    vals = np.asarray(json.loads(r.closed_fractions_json), float)
    names = components.loc[json.loads(r.source_record_ids_json), "component"].tolist()
    # Source order is audited before roles are changed.
    assert len(names) == len(roles) == len(vals)
    for k, name in enumerate(names):
        if name in carbonate and roles[k] == "intermediate":
            roles[k] = "labile"
            changed.append({"vector_id":r.vector_id,"component":name,
                            "previous":"intermediate","alternative":"labile"})
    sums = {role:float(vals[np.asarray(roles)==role].sum()) for role in ("labile","intermediate","stable")}
    assert min(sums.values()) > 0
    mapping.at[i,"roles_json"] = json.dumps(roles)
    mapping.at[i,"alr_labile"] = np.log(sums["labile"]/sums["stable"])
    mapping.at[i,"alr_intermediate"] = np.log(sums["intermediate"]/sums["stable"])
    mapping.at[i,"z_observed"] = np.sqrt(.5)*mapping.at[i,"alr_labile"]
    for role,value in sums.items(): mapping.at[i,"summed_"+role] = value
mapping["z0"] = mapping.groupby("series_id").z_observed.transform("first")
mapping["delta_z"] = mapping.z_observed - mapping.z0
pd.DataFrame(changed).to_csv(OUT/"mapping_changed_components.csv",index=False)
mapping.to_csv(OUT/"alternative_mapping_states.csv",index=False)
quality = states[states.cluster_id.ne("FLORIDA_AS_GREENHOUSE_PROGRAM")].copy()

def evaluate_case(label, data, pairs, seed):
    fit.OUT = OUT / "fits" / label
    fit.OUT.mkdir(parents=True, exist_ok=True)
    predictions=[]; manifests=[]
    for k,(name,training,test) in enumerate(pairs):
        trace = fit.runfit(training, name, seed+k)
        selected_name = name
        initial_meta=json.loads((fit.OUT/name/"fit_manifest.json").read_text("utf-8"))
        # A numerical convergence repair is outcome-independent: priors, data,
        # graph, split and seed remain fixed; retain the first-run diagnostics.
        if not initial_meta["convergence"]["gate_passed"]:
            selected_name=name+"_target99"
            trace=fit.runfit(training,selected_name,seed+k,target_accept=.99)
            repaired=json.loads((fit.OUT/selected_name/"fit_manifest.json").read_text("utf-8"))
            if not repaired["convergence"]["gate_passed"]:
                raise RuntimeError("Convergence gate still failed: "+selected_name)
        param = parameters(trace)
        t,scale = scale_and_strata(training,training[~training.is_anchor],test.copy())
        t["z_predicted"],t["pi90_lower"],t["pi90_upper"] = prediction(
            param,t.time_day,t.z0,t.t0,t.vector_id,seed=seed+k)
        t["model"]=label
        t["test_name"]=name
        predictions.append(t)
        manifest=json.loads((fit.OUT/selected_name/"fit_manifest.json").read_text("utf-8"))
        manifest.update(test_name=name,test_programs=sorted(test.cluster_id.unique()),
                        test_postanchor_n=len(test),training_only_scaling=scale,
                        selected_fit_folder=selected_name,
                        initial_diagnostics=initial_meta["convergence"])
        manifests.append(manifest)
    d=pd.concat(predictions,ignore_index=True)
    d.to_csv(OUT/f"{label}_predictions.csv",index=False)
    (OUT/f"{label}_fit_manifest.json").write_text(json.dumps(manifests,indent=2),encoding="utf-8")
    return d

def main():
    cases = cli[1:] or ["mapping","quality","lomo"]
    if "mapping" in cases:
        pairs=[(f"fold_{k+1}",mapping[mapping.cluster_id.ne(c)],
                mapping[mapping.cluster_id.eq(c)&~mapping.is_anchor])
               for k,c in enumerate(sorted(mapping.cluster_id.unique()))]
        evaluate_case("carbonate_to_labile",mapping,pairs,202610070)
    if "quality" in cases:
        pairs=[(f"fold_{k+1}",quality[quality.cluster_id.ne(c)],
                quality[quality.cluster_id.eq(c)&~quality.is_anchor])
               for k,c in enumerate(sorted(quality.cluster_id.unique()))]
        evaluate_case("exclude_marginal_means",quality,pairs,202610170)
    if "lomo" in cases:
        metals=sorted(states.metal.unique())
        records=[]; registry=[]
        for metal in metals:
            excluded=set(states.loc[states.metal.eq(metal),"cluster_id"])
            test=states[states.metal.eq(metal)&~states.is_anchor].copy()
            train=states[~states.cluster_id.isin(excluded)]
            if len(excluded)==1:
                g=original_predictions[original_predictions.metal.eq(metal)].copy()
                g["test_name"]=metal
                g["model"]="leave_one_metal_out"
                records.append(g)
                registry.append({"metal":metal,"excluded_programs":sorted(excluded),
                                 "training_programs":sorted(train.cluster_id.unique()),
                                 "fit_reused":"identical primary LOCO split"})
            else:
                g=evaluate_case("leave_Cd_programs_out",states,[("Cd",train,test)],202610270)
                g["test_name"]=metal;g["model"]="leave_one_metal_out";records.append(g)
                registry.append({"metal":metal,"excluded_programs":sorted(excluded),
                                 "training_programs":sorted(train.cluster_id.unique()),
                                 "fit_reused":False})
        pd.concat(records,ignore_index=True).to_csv(OUT/"lomo_predictions.csv",index=False)
        (OUT/"lomo_registry.json").write_text(json.dumps(registry,indent=2),encoding="utf-8")
    print("SENSITIVITY FITS FINISHED",cases,flush=True)

if __name__=="__main__":
    main()
