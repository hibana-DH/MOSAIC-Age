"""Independent checks of auxiliary fits, fold separation and source identities.

No primary Bayesian refit is performed. Requires only NumPy and pandas.
"""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
CODE=HERE.parent
OUT=HERE/"outputs"
checks=[]

def check(name,ok,detail=None):
    checks.append(dict(check=name,passed=bool(ok),detail=detail))
    if not ok:raise AssertionError(name)

def main():
    s=pd.read_csv(HERE/"inputs/compatible_P1_states_and_exposure.csv")
    primary=pd.read_csv(CODE/"primary/outputs/bayesian/eligible_role_summed_states.csv")
    p=pd.read_csv(OUT/"nested_predictions.csv")
    fits=json.loads((OUT/"fold_fits.json").read_text("utf-8"))
    ids=set(s.loc[~s.is_anchor,"vector_id"])
    check("62 states, 17 measured anchors, 45 scored states",len(s)==62 and s.is_anchor.sum()==17 and len(ids)==45)
    check("No duplicated series-time states",not s.duplicated(["series_id","time_day"]).any())
    check("Subset of unchanged primary state definitions",set(s.vector_id).issubset(primary.vector_id))
    q=primary.set_index("vector_id").loc[s.vector_id]
    for col in ["summed_labile","summed_intermediate","summed_stable","z_observed","z0","t0","time_day"]:
        check("Unchanged primary "+col,np.allclose(s[col],q[col],rtol=0,atol=2e-12))
    check("Dimensionless role-summed response",np.allclose(s.z_observed,np.log(s.summed_labile/s.summed_stable)/np.sqrt(2),rtol=0,atol=2e-12))
    raw=pd.read_csv(CODE/"primary/inputs/formal_p1_source_components_frozen.csv",low_memory=False)
    rawids=set(raw.record_id)
    check("All component source identifiers exist",all(set(json.loads(x)).issubset(rawids) for x in s.source_record_ids_json))
    check("Identical post-anchor population for all four models",set(p.model)=={"M0","M1","M2","M3"} and all(set(g.vector_id)==ids and len(g)==45 for _,g in p.groupby("model")))
    check("Every output is held out and excludes anchors",(p.cluster_id==p.holdout_cluster).all() and not p.is_anchor.any() and (p.time_day>p.t0).all())
    check("BP005 isotope dose and nonzero anchor",s.loc[s.cluster_id=="UNIQUE_BP005","nominal_metal_mg_kg"].eq(.6).all() and s.loc[s.cluster_id=="UNIQUE_BP005","t0"].eq(7).all())
    check("N25 Table 6 sandy-loam states use Table 1 saturated-paste pH 7.60",
          s.loc[s.cluster_id.str.startswith("N25"),"pH"].eq(7.60).all()
          and s.cluster_id.str.startswith("N25").sum()==24)
    check("All 62 auxiliary states have matched source pH",s.pH.notna().sum()==62)
    check("N25 pH measurement protocol is preserved",
          s.loc[s.cluster_id.str.startswith("N25"),"pH_definition"].eq(
              "initial sandy-loam soil pH measured in saturated paste").all())
    check("No watering converted to metal input",s.metal_input_events.eq(1).all())
    # Independently assemble the matrix and normal equations, without importing fitter.
    post=s[~s.is_anchor]
    max_err=0.
    for f in fits:
        hold=f["holdout_cluster"]
        tr=post[post.cluster_id!=hold]
        te=p[(p.holdout_cluster==hold)&(p.model==f["model"])]
        check("Three disjoint training programs "+hold+"/"+f["model"],tr.cluster_id.nunique()==3 and len(tr)==f["training_states"] and hold not in set(tr.cluster_id))
        for key,values in [("E",np.log1p(tr.nominal_metal_mg_kg)),("pH",tr.pH.dropna())]:
            med=np.median(values); scale=1.4826*np.median(abs(values-med))
            if scale<1e-9:scale=np.std(values)
            check("Training-only scaling "+hold+"/"+f["model"]+"/"+key,np.allclose(f["scales"][key],[med,max(scale,1e-9)],rtol=0,atol=2e-12))
        def matrix(df):
            dt=np.exp(-f["k"]*df.t0.to_numpy())-np.exp(-f["k"]*df.time_day.to_numpy())
            exposure=np.log1p(df.nominal_metal_mg_kg.to_numpy())
            xe=(exposure-f["scales"]["E"][0])/f["scales"]["E"][1]
            ph=(df.pH.to_numpy()-f["scales"]["pH"][0])/f["scales"]["pH"][1]
            ph=np.nan_to_num(ph,nan=0.)
            x=[dt]
            if f["model"]!="M0":x.append(dt*exposure*xe)
            if f["model"] in ["M2","M3"] and f["pH_enabled"]:x.append(dt*exposure*ph)
            if f["model"]=="M3":x.append(dt*exposure*xe**2)
            return np.array(x).T,dt
        x,dt=matrix(tr)
        w=tr.cluster_id.map(1/tr.cluster_id.value_counts()).to_numpy()
        check("Equal total training weight per program "+hold+"/"+f["model"],np.allclose(pd.Series(w,index=tr.index).groupby(tr.cluster_id).sum(),1))
        y=(tr.z_observed-tr.z0).to_numpy()
        b=np.linalg.solve((x*w[:,None]).T@x+np.diag([.1]+[1]*(x.shape[1]-1)),(x*w[:,None]).T@y)
        check("Independent ridge coefficient reconstruction "+hold+"/"+f["model"],np.allclose(b,f["coefficients"],rtol=1e-11,atol=1e-11))
        residual=y-x@b
        variance=np.dot(w,residual**2)/w.sum()
        tx,td=matrix(te)
        point=te.z0.to_numpy()+tx@b
        max_err=max(max_err,float(abs(point-te.predicted_value).max()))
        slope=[]
        for cid in tr.cluster_id.unique():
            mask=tr.cluster_id.to_numpy()==cid
            slope.append(np.dot(dt[mask],residual[mask])/np.dot(dt[mask],dt[mask]))
        sd=np.sqrt(variance+(td**2*np.var(slope,ddof=1) if f["model"]=="M3" else 0.))
        check("Point and interval reconstruction "+hold+"/"+f["model"],np.allclose(point,te.predicted_value,atol=1e-11) and np.allclose(point-1.645*sd,te.lower90,atol=1e-11) and np.allclose(point+1.645*sd,te.upper90,atol=1e-11))
        anchor=s[(s.cluster_id==hold)&s.is_anchor]
        check("Observed anchor is reproduced exactly "+hold+"/"+f["model"],np.array_equal(matrix(anchor)[0],np.zeros((len(anchor),len(b)))))
    # Independent macro means and paired whole-program bootstrap.
    cm=pd.read_csv(OUT/"cluster_equal_metrics.csv")
    pdiff=pd.read_csv(OUT/"paired_differences.csv")
    cluster_metrics={}
    for model,g in p.groupby("model"):
        cluster_metrics[model]={
            metric:np.array([np.sqrt(np.mean((h.predicted_value-h.z_observed)**2)) if metric=="rmse" else np.mean(abs(h.predicted_value-h.z_observed)) for _,h in g.groupby("cluster_id",sort=True)])
            for metric in ["rmse","mae"]}
    draw=np.random.default_rng(20261013).integers(0,4,size=(2000,4))
    for model in cluster_metrics:
        for metric in ["rmse","mae"]:
            vals=cluster_metrics[model][metric]
            estimate=cm[(cm.model==model)&(cm.metric==metric)].iloc[0]
            delta=vals-cluster_metrics["M0"][metric]
            row=pdiff[(pdiff.model==model)&(pdiff.metric==metric)].iloc[0]
            interval=np.quantile(delta[draw].mean(axis=1),[.025,.975])
            check("Independent macro and paired interval "+model+"/"+metric,np.allclose([vals.mean(),delta.mean(),*interval],[estimate.estimate,row.difference,row.lower95,row.upper95],atol=1e-12))
    check("M0 has lowest observed macro RMSE",all(cluster_metrics["M0"]["rmse"].mean()<=v["rmse"].mean() for v in cluster_metrics.values()))
    report=dict(status="PASS",checks=checks,passed=len(checks),maximum_independent_prediction_difference=max_err)
    (OUT/"independent_verification.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),"utf-8")
    print(f"PASS: {len(checks)} independent source, formula, fold, metric and preservation checks.")

if __name__ == "__main__":
    main()
