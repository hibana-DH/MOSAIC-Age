"""Paired wetland and complete-program resampling diagnostics."""
from pathlib import Path
import json
import itertools
import numpy as np
import pandas as pd
BASE = Path(__file__).resolve().parent
CODE = BASE.parent
OUT = BASE / "outputs"
P1 = CODE / "primary/outputs/bayesian"
def write_json(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), "utf-8")

def cor(x,y,rank=False):
    x,y=pd.Series(np.asarray(x,float)),pd.Series(np.asarray(y,float))
    if len(x)<2 or x.std()<1e-12 or y.std()<1e-12:return np.nan
    return float(x.rank().corr(y.rank()) if rank else x.corr(y))

def diagnostic_tables():
    w=pd.read_csv(P1/"wetland_40_primary_predictions.csv")
    w=w[~w.is_anchor].copy()
    w["observed_change"]=w.z_observed-w.z0;w["predicted_change"]=w.z_predicted-w.z0
    obscent=w.z_observed-w.groupby("series_id").z_observed.transform("mean")
    predcent=w.z_predicted-w.groupby("series_id").z_predicted.transform("mean")
    end=w[w.time_day.eq(60)]
    values={"states":32,"series":8,"experimental_programs":1,
            "overall_Pearson":cor(w.z_observed,w.z_predicted),
            "anchor_change_Pearson":cor(w.observed_change,w.predicted_change),
            "within_series_centered_Pearson":cor(obscent,predcent),
            "reference_RMSE":float(np.sqrt(np.mean((w.z_predicted-w.z_observed)**2))),
            "persistence_RMSE":float(np.sqrt(np.mean((w.z0-w.z_observed)**2))),
            "day60_prediction_anchor_Spearman":cor(end.z_predicted,end.z0,True),
            "day60_observed_prediction_Spearman":cor(end.z_observed,end.z_predicted,True),
            "day60_observed_anchor_Spearman":cor(end.z_observed,end.z0,True)}
    write_json("fifth_wetland_level_change_diagnostics.json",values)
    pd.DataFrame([{"quantity":k,"value":v} for k,v in values.items()]).to_csv(OUT/"fifth_wetland_level_change_diagnostics.csv",index=False)
    e=pd.read_csv(OUT/"120d_paired_endpoint_contrasts.csv")
    e["concentration_block"]=e.series_id.str.rsplit("_",n=1).str[-1]
    sums=[]
    # Exact enumeration of four-block resamples: both metals in a treatment
    # concentration remain together. This is within-program descriptive
    # sensitivity, not a confidence interval over independent wetlands.
    for version,g in e.groupby("version"):
        blocks=sorted(g.concentration_block.unique())
        draws=[]
        for idx in itertools.product(range(4),repeat=4):
            q=pd.concat([g[g.concentration_block.eq(blocks[i])] for i in idx])
            draws.append([np.sqrt(np.mean(q.sequential_error**2))-np.sqrt(np.mean(q.persistence_error**2)),
                          q.delta_abs_sequential_minus_persistence.mean(),
                          q.delta_squared_sequential_minus_persistence.mean()])
        vals=[np.sqrt(np.mean(g.sequential_error**2))-np.sqrt(np.mean(g.persistence_error**2)),
              g.delta_abs_sequential_minus_persistence.mean(),
              g.delta_squared_sequential_minus_persistence.mean()]
        for j,metric in enumerate(["delta_RMSE","delta_MAE","delta_MSE"]):
            lo,hi=np.quantile(np.asarray(draws)[:,j],[.025,.975])
            sums.append({"version":version,"metric":metric,"estimate":vals[j],"q025":lo,"q975":hi,
                         "concentration_blocks":4,"endpoints":8,"programs":1,"resamples":256,
                         "scope":"descriptive within-program concentration-block resampling; paired Cu/Zn preserved; not between-program CI"})
    pd.DataFrame(sums).to_csv(OUT/"fifth_120d_paired_block_sensitivity.csv",index=False)
    # Full metric table already computed from the unchanged OOF predictions.
    ci=pd.read_csv(OUT/"all_cluster_bootstrap_CI.csv")
    levels=pd.read_csv(OUT/"all_evaluation_levels.csv")
    ci[ci.dataset.isin(["formal_P1","frozen_holdout"])].to_csv(OUT/"fifth_complete_primary_metric_CI.csv",index=False)
    levels[levels.dataset.isin(["formal_P1","frozen_holdout","wetland_32","wetland_60d_8"])].to_csv(OUT/"fifth_all_reporting_levels.csv",index=False)
    return values

def level_intervals():
    from compute_metrics import score,FIELDS
    f=pd.read_csv(P1/"p1_loco_predictions.csv")
    f=f[f.model.eq("hierarchical_p1_summary_runtime")].copy()
    h=pd.read_csv(CODE/"holdout/outputs/holdout_revised_predictions.csv")
    h=h[h.model.eq("hierarchical_p1_summary_runtime")].rename(columns={
        "cluster":"cluster_id","time":"time_day","anchor_time":"t0","anchor":"z0",
        "observed":"z_observed","predicted":"z_predicted","lower_90":"pi90_lower","upper_90":"pi90_upper"})
    from prepare_inputs import scale_and_strata
    states=pd.read_csv(P1/"eligible_role_summed_states.csv")
    h,_=scale_and_strata(states,states[~states.is_anchor],h)
    results=[]
    def mean_valid(a,axis=0):
        a=np.asarray(a,float);count=np.isfinite(a).sum(axis=axis)
        return np.divide(np.nansum(a,axis=axis),count,out=np.full(np.asarray(count).shape,np.nan),where=count>0)
    for name,g in [("formal_P1",f),("frozen_holdout",h)]:
        ids=sorted(g.cluster_id.unique())
        pieces=[g[g.cluster_id.eq(x)] for x in ids]
        cs=np.array([[score(x)[c] for c in FIELDS] for x in pieces])
        ss=[np.array([[score(z)[c] for c in FIELDS] for _,z in x.groupby("series_id")]) for x in pieces]
        point={"record_pooled":[score(g)[c] for c in FIELDS],
               "series_macro":mean_valid(np.concatenate(ss)),
               "cluster_macro":mean_valid(cs)}
        draws={k:[] for k in point}
        for idx in np.random.default_rng(20261007).integers(0,len(ids),size=(2000,len(ids))):
            draws["cluster_macro"].append(mean_valid(cs[idx]))
            draws["series_macro"].append(mean_valid(np.concatenate([ss[i] for i in idx])))
            joined=pd.concat([pieces[i] for i in idx],ignore_index=True)
            q=score(joined)
            draws["record_pooled"].append([q[c] for c in FIELDS])
        for level,a in draws.items():
            arr=np.asarray(a)
            for j,metric in enumerate(FIELDS):
                valid=arr[:,j][np.isfinite(arr[:,j])]
                lo,hi=np.quantile(valid,[.025,.975]) if len(valid) else (np.nan,np.nan)
                results.append({"dataset":name,"level":level,"metric":metric,
                    "estimate":point[level][j],"lower95":lo,"upper95":hi,
                    "programs":len(ids),"bootstrap_n":2000,
                    "scope":"complete-program resampling with multiplicity; fixed predictions; two-program intervals descriptive" })
    pd.DataFrame(results).to_csv(OUT/"fifth_metric_CI_all_levels.csv",index=False)

if __name__ == "__main__":
    diagnostic_tables()
    level_intervals()
    print("Paired and multilevel diagnostics completed.")
