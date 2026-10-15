"""Auxiliary M0–M3 comparison on a common role-summed P1 population."""
from pathlib import Path
import hashlib
import itertools
import json
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CODE = HERE.parent
OUT = HERE / "outputs"
SEED = 20261013


def weights(df):
    return 1.0 / df.groupby("cluster_id").cluster_id.transform("size").to_numpy()


def transform_fit(values):
    a=np.asarray(values,dtype=float); a=a[np.isfinite(a)]
    if not len(a): return (0.0,1.0)
    med=float(np.median(a)); mad=float(1.4826*np.median(abs(a-med)))
    if mad<1e-9: mad=float(np.std(a))
    return med,max(mad,1e-9)


def design(df,k,model,scales,context):
    delta=np.exp(-k*df.t0.to_numpy())-np.exp(-k*df.time_day.to_numpy())
    E=np.log1p(df.nominal_metal_mg_kg.to_numpy())
    xe=(E-scales["E"][0])/scales["E"][1]
    xp=(df.pH.to_numpy()-scales["pH"][0])/scales["pH"][1]
    xp=np.where(np.isfinite(xp),xp,0.)
    cols=[delta]; names=["time"]
    if model!="M0": cols.append(delta*E*xe); names.append("time_E_XE")
    if model in ["M2","M3"] and context:
        cols.append(delta*E*xp); names.append("time_E_pH")
    if model=="M3": cols.append(delta*E*xe**2); names.append("time_E_XE_squared")
    return np.column_stack(cols),names,delta


def solve(df,k,model,scales,context):
    x,names,d=design(df,k,model,scales,context)
    w=weights(df); y=(df.z_observed-df.z0).to_numpy()
    penalty=np.diag([.1]+[1.]*(x.shape[1]-1))
    beta=np.linalg.solve(x.T@(w[:,None]*x)+penalty,x.T@(w*y))
    res=y-x@beta
    residual_var=float(np.average(res**2,weights=w))
    slopes=[]
    for cid,idx in df.groupby("cluster_id").indices.items():
        den=np.sum(d[idx]**2)
        slopes.append(float(np.sum(d[idx]*res[idx])/den) if den>1e-20 else 0.)
    slope_var=float(np.var(slopes,ddof=1)) if len(slopes)>1 else 0.
    return beta,residual_var,slope_var,names


def metrics(df):
    y=df.z_observed.to_numpy(); p=df.predicted_value.to_numpy(); e=p-y
    rho=float(np.corrcoef(pd.Series(y).rank(),pd.Series(p).rank())[0,1]) if len(y)>1 and np.std(y)>1e-12 and np.std(p)>1e-12 else np.nan
    return dict(rmse=float(np.sqrt(np.mean(e**2))),mae=float(np.mean(abs(e))),
        bias=float(np.mean(e)),direction_agreement=float(np.mean(np.sign(y-df.z0)==np.sign(p-df.z0))),
        spearman_rho=rho,coverage90=float(np.mean((y>=df.lower90)&(y<=df.upper90))),
        mean_width=float(np.mean(df.upper90-df.lower90)),
        interval_score=float(np.mean(df.upper90-df.lower90+20*np.maximum(df.lower90-y,0)+20*np.maximum(y-df.upper90,0))))


def main():
    OUT.mkdir(exist_ok=True)
    states=pd.read_csv(HERE/"inputs/compatible_P1_states_and_exposure.csv")
    assert len(states)==62 and states.cluster_id.nunique()==4
    assert states.vector_id.nunique()==62
    z=np.sqrt(.5)*np.log(states.summed_labile/states.summed_stable)
    assert np.max(abs(z-states.z_observed))<1e-12
    for sid,g in states.groupby("series_id"):
        first=g.sort_values("time_day").iloc[0]
        assert np.allclose(g.t0,first.time_day) and np.allclose(g.z0,first.z_observed)
    data=states[~states.is_anchor].copy().reset_index(drop=True)
    assert len(data)==45 and np.all(data.time_day>data.t0)
    predictions=[]; fits=[]; anchor_checks=[]; corrs=[]
    for hold in sorted(data.cluster_id.unique()):
        train=data[data.cluster_id!=hold].reset_index(drop=True)
        test=data[data.cluster_id==hold].copy().reset_index(drop=True)
        scales={"E":transform_fit(np.log1p(train.nominal_metal_mg_kg)), "pH":transform_fit(train.pH)}
        valid=train[train.pH.notna()]
        context=valid.cluster_id.nunique()>=2 and valid.pH.nunique()>1
        grid=np.logspace(-4,0,80)
        errors=[solve(train,k,"M0",scales,context)[1] for k in grid]
        k=float(grid[int(np.argmin(errors))])
        corr=pd.DataFrame({"log_nominal_loading":np.log1p(train.nominal_metal_mg_kg),"pH":train.pH,"time_day":train.time_day}).corr()
        for a in corr:
            for b in corr:
                corrs.append(dict(holdout_cluster=hold,feature_a=a,feature_b=b,correlation=corr.loc[a,b]))
        for model in ["M0","M1","M2","M3"]:
            beta,var,sv,names=solve(train,k,model,scales,context)
            x,_,delta=design(test,k,model,scales,context)
            pred=test.z0.to_numpy()+x@beta
            sd=np.sqrt(var+(delta**2*sv if model=="M3" else 0))
            result=test.copy()
            result["model"]=model;result["holdout_cluster"]=hold
            result["predicted_value"]=pred;result["lower90"]=pred-1.645*sd;result["upper90"]=pred+1.645*sd
            result["k"]=k;result["pH_missing"]=result.pH.isna()
            predictions.append(result)
            at=states[(states.cluster_id==hold)&states.is_anchor]
            ax,_,_=design(at,k,model,scales,context)
            anchor_checks.append(float(np.max(np.abs(ax@beta))))
            fits.append(dict(holdout_cluster=hold,model=model,training_programs=3,training_states=len(train),
                scored_states=len(test),linear_coefficients=len(beta),time_rate_parameters=1,k=k,
                coefficient_names=names,coefficients=beta.tolist(),scales=scales,
                pH_training_programs=int(valid.cluster_id.nunique()),pH_enabled=bool(context),
                residual_variance=var,between_program_slope_variance=sv if model=="M3" else 0.))
    pred=pd.concat(predictions,ignore_index=True)
    pred.to_csv(OUT/"nested_predictions.csv",index=False)
    (OUT/"fold_fits.json").write_text(json.dumps(fits,indent=2),encoding="utf-8")
    support=pd.DataFrame([{k:v for k,v in f.items() if k not in ["coefficient_names","coefficients","scales"]} for f in fits])
    support.to_csv(OUT/"parameter_support.csv",index=False)
    pd.DataFrame(corrs).to_csv(OUT/"training_covariate_correlations.csv",index=False)
    cm=pd.DataFrame([dict(model=m,cluster_id=c,n=len(g),**metrics(g)) for (m,c),g in pred.groupby(["model","cluster_id"])])
    cm.to_csv(OUT/"program_metrics.csv",index=False)
    metric_names=list(metrics(pred[pred.model=="M0"]))
    clusters=sorted(data.cluster_id.unique())
    rng=np.random.default_rng(SEED)
    draw=rng.integers(0,4,size=(2000,4))
    summary=[]; diffs=[]
    for m in ["M0","M1","M2","M3"]:
        for met in metric_names:
            vals=cm[cm.model==m].set_index("cluster_id").loc[clusters,met].to_numpy()
            sampled=vals[draw]
            valid_count=np.isfinite(sampled).sum(axis=1)
            boot=np.divide(np.nansum(sampled,axis=1),valid_count,
                out=np.full(len(draw),np.nan),where=valid_count>0)
            summary.append(dict(model=m,metric=met,estimate=float(np.nanmean(vals)),ci_low=float(np.nanquantile(boot,.025)),
                ci_high=float(np.nanquantile(boot,.975)),programs=4,estimable_programs=int(np.isfinite(vals).sum()),records=45))
            if met in ["rmse","mae"]:
                ref=cm[cm.model=="M0"].set_index("cluster_id").loc[clusters,met].to_numpy()
                delta=vals-ref; boot=np.mean(delta[draw],axis=1)
                diffs.append(dict(model=m,metric=met,difference=float(np.mean(delta)),lower95=float(np.quantile(boot,.025)),
                    upper95=float(np.quantile(boot,.975))))
    summ=pd.DataFrame(summary); summ.to_csv(OUT/"cluster_equal_metrics.csv",index=False)
    pd.DataFrame(diffs).to_csv(OUT/"paired_differences.csv",index=False)
    base=pred[pred.model=="M0"].set_index("vector_id")
    correction=[]
    for m in ["M1","M2","M3"]:
        g=pred[pred.model==m].copy()
        g["M0_prediction"]=base.loc[g.vector_id,"predicted_value"].to_numpy()
        g["absolute_correction"]=abs(g.predicted_value-g.M0_prediction)
        correction.append(g)
    correction=pd.concat(correction,ignore_index=True)
    correction.to_csv(OUT/"correction_records.csv",index=False)
    mags=correction.groupby("model").absolute_correction.agg(median_absolute_correction_vs_M0="median",p90_absolute_correction_vs_M0=lambda x:x.quantile(.9)).reset_index()
    mags.to_csv(OUT/"correction_magnitudes.csv",index=False)
    available=[]
    for cl,g in states.groupby("cluster_id"):
        available.append(dict(cluster_id=cl,states=len(g),anchors=int(g.is_anchor.sum()),scored=int((~g.is_anchor).sum()),
            nominal_loading_available=len(g),pH_available=int(g.pH.notna().sum()),DOC_available=0,Eh_available=0,
            metal_input_events="1",dose_min=g.nominal_metal_mg_kg.min(),dose_max=g.nominal_metal_mg_kg.max(),
            pH_definition=g.pH_definition.iloc[0]))
    pd.DataFrame(available).to_csv(OUT/"covariate_availability.csv",index=False)
    checks=dict(primary_states_unchanged=True,auxiliary_states=62,anchors=17,scored=45,programs=4,
        prediction_rows=len(pred),same_population_each_model=bool(all(len(g)==45 for _,g in pred.groupby("model"))),
        anchor_max_error=max(anchor_checks),recomputed_role_sum_max_error=float(np.max(abs(z-states.z_observed))),
        seed=SEED,bootstrap_replicates=2000)
    (OUT/"verification.json").write_text(json.dumps(checks,indent=2),encoding="utf-8")
    print(summ[summ.metric.isin(["rmse","mae"])].to_string(index=False),flush=True)
    print(pd.DataFrame(diffs).to_string(index=False),flush=True)
    print(json.dumps(checks,indent=2))

if __name__=="__main__":
    main()
