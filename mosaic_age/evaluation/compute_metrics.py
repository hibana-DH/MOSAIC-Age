"""Recompute evaluation metrics from released primary and sensitivity fits.

The main model and all existing sensitivities retain their identities. Complete
experimental programs, not time points, are the bootstrap resampling unit.
"""
from pathlib import Path
import ast, hashlib, json, sys
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/"outputs"; INP=BASE/"inputs"; OUT.mkdir(exist_ok=True)
P1=BASE.parent/"primary"
sys.path.insert(0,str(P1))
from p1_bayesian_runtime import prediction,MAIN
from prepare_inputs import scale_and_strata

LEVELS=[.50,.80,.90,.95]
FIELDS=["rmse","mae","bias","coverage","mean_width","median_width","interval_score",
        "direction","pearson","spearman","calibration_slope","nrmse_train_iqr"]
params=json.loads((P1/"outputs/bayesian/frozen_runtime_parameters.json").read_text("utf-8"))
folds=json.loads((P1/"outputs/bayesian/fold_manifest.json").read_text("utf-8"))
states=pd.read_csv(P1/"outputs/bayesian/eligible_role_summed_states.csv")
allp=pd.read_csv(P1/"outputs/bayesian/p1_loco_predictions.csv")
main=allp[allp.model.eq(MAIN)].copy()

def corr(a,b,rank=False):
    a=np.asarray(a,float); b=np.asarray(b,float)
    if len(a)<2 or np.ptp(a)<1e-12 or np.ptp(b)<1e-12:return np.nan
    if rank:a=pd.Series(a).rank().to_numpy();b=pd.Series(b).rank().to_numpy()
    return float(np.corrcoef(a,b)[0,1])

def score(g,nominal=.9):
    y=g.z_observed.to_numpy(float);p=g.z_predicted.to_numpy(float)
    lo=g.pi90_lower.to_numpy(float);hi=g.pi90_upper.to_numpy(float)
    e=p-y; w=hi-lo;alpha=1-nominal
    out=dict(n=len(g),rmse=float(np.sqrt(np.mean(e*e))),mae=float(np.mean(abs(e))),
             bias=float(e.mean()),coverage=float(np.mean((y>=lo)&(y<=hi))),
             mean_width=float(w.mean()),median_width=float(np.median(w)),
             interval_score=float(np.mean(w+2/alpha*np.maximum(lo-y,0)+2/alpha*np.maximum(y-hi,0))),
             direction=float(np.mean(np.sign(np.round(p-g.z0,12))==np.sign(np.round(y-g.z0,12)))),
             pearson=corr(y,p),spearman=corr(y,p,True),
             calibration_slope=float(np.polyfit(p,y,1)[0]) if len(p)>1 and np.ptp(p)>1e-12 else np.nan)
    out["nrmse_train_iqr"]=float(np.sqrt(np.mean((e/g.train_iqr.to_numpy())**2))) if "train_iqr" in g else np.nan
    return out

def program_table(g,nominal=.9):
    return pd.DataFrame([dict(cluster_id=c,**score(h,nominal)) for c,h in g.groupby("cluster_id")])

def macro(g,nominal=.9):
    cc=program_table(g,nominal)
    return dict(n=len(g),programs=len(cc),series=g.series_id.nunique(),
                **cc[FIELDS].mean().to_dict())

def ci_from_programs(cc,seed=20261007):
    vals=cc[FIELDS].to_numpy(float);n=len(cc)
    idx=np.random.default_rng(seed).integers(0,n,size=(2000,n))
    with np.errstate(invalid="ignore"):
        a=vals[idx];valid=np.isfinite(a);count=valid.sum(axis=1)
        draws=np.divide(np.where(valid,a,0).sum(axis=1),count,
                        out=np.full((2000,len(FIELDS)),np.nan),where=count>0)
    rows=[]
    for j,f in enumerate(FIELDS):
        vv=draws[:,j];vv=vv[np.isfinite(vv)]
        est=cc[f].mean()
        low,hi=np.quantile(vv,[.025,.975]) if len(vv) and n>=2 else [np.nan,np.nan]
        rows.append(dict(metric=f,estimate=est,lower95=low,upper95=hi,programs=n,
                         estimable_programs=int(cc[f].notna().sum()),bootstrap_n=2000,
                         interpretation="fixed_prediction_program_resampling" if n>2 else "descriptive_few_programs_no_population_calibration" if n==2 else "single_program_no_between_program_CI"))
    return pd.DataFrame(rows)

def mc_intervals(g,p,ids,seed):
    output=[]
    for (_,r),key in zip(g.iterrows(),ids):
        rng=np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}|{MAIN}|{key}".encode()).digest()[:8],"little"))
        dx=np.log1p(r.time_day)-np.log1p(r.t0)
        draws=r.z0+np.sqrt(.5)*(rng.normal(p["beta_alr_mean"],p["beta_alr_sd"],4000)*dx+
                                rng.normal(0,p["sigma_alr_mean"],4000))
        for nominal in LEVELS:
            lo,hi=np.quantile(draws,[(1-nominal)/2,(1+nominal)/2])
            row=r.to_dict();row.update(nominal=nominal,pi90_lower=lo,pi90_upper=hi)
            output.append(row)
    return pd.DataFrame(output)

def run():
    report={}
    datasets={"formal_P1":main}
    hold=pd.read_csv(BASE.parent/"holdout/outputs/holdout_revised_predictions.csv")
    hold=hold[hold.model.eq(MAIN)].rename(columns={"cluster":"cluster_id","time":"time_day",
        "anchor_time":"t0","anchor":"z0","observed":"z_observed","predicted":"z_predicted",
        "lower_90":"pi90_lower","upper_90":"pi90_upper","state_id":"vector_id"})
    hold,_=scale_and_strata(states,states[~states.is_anchor],hold)
    datasets["frozen_holdout"]=hold
    wet=pd.read_csv(P1/"outputs/bayesian/wetland_40_primary_predictions.csv")
    wet["vector_id"]=wet.series_id+"|"+wet.time_day.astype(str)
    wet["method"]="wetland_five_fraction_sequential_extraction";wet["metal"]=wet.metal.astype(str)
    wet,_=scale_and_strata(states,states[~states.is_anchor],wet)
    datasets["wetland_32"]=wet[~wet.is_anchor].copy()
    datasets["wetland_60d_8"]=wet[wet.time_day.eq(60)].copy()
    # Additional-family eligibility and mapping are specified in the input tables.
    # Retain both the supported-method and unseen-method strata.
    add=pd.read_csv(INP/"additional_Tang_family_states.csv")
    add=add[~add.is_anchor].copy()
    add["z_predicted"],add["pi90_lower"],add["pi90_upper"]=prediction(
        params,add.time_day,add.z0,add.t0,add.vector_id)
    add,_=scale_and_strata(states,states[~states.is_anchor],add)
    add.to_csv(OUT/"additional_family_predictions.csv",index=False)
    additional_comparators=[]
    for metal,g in add.groupby("metal"):
        for label,col in [("frozen_primary","z_predicted"),("anchor_persistence","z0")]:
            err=g[col]-g.z_observed
            additional_comparators.append(dict(metal=metal,comparator=label,n=len(g),
                rmse=float(np.sqrt(np.mean(err**2))),mae=float(np.mean(abs(err))),
                spearman=corr(g.z_observed,g[col],True),
                interpretation="five_endpoints_within_one_shared_research_family"))
    pd.DataFrame(additional_comparators).to_csv(OUT/"additional_family_persistence_comparison.csv",index=False)
    datasets["additional_family_all"]=add
    datasets["additional_family_Cd"]=add[add.metal.eq("Cd")]
    datasets["additional_family_As_unseen_method"]=add[add.metal.eq("As")]
    combined=pd.concat([hold,add],ignore_index=True)
    datasets["external_3_families_descriptive"]=combined
    # Do not promote the new family into the original frozen holdout registry.
    rows=[];cis=[];series=[];progs=[];strata=[]
    for name,g in datasets.items():
        rows.append(dict(dataset=name,level="cluster_macro",**macro(g)))
        rows.append(dict(dataset=name,level="record_pooled",programs=g.cluster_id.nunique(),series=g.series_id.nunique(),**score(g)))
        st=pd.DataFrame([dict(series_id=s,cluster_id=h.cluster_id.iloc[0],**score(h)) for s,h in g.groupby("series_id")])
        rows.append(dict(dataset=name,level="series_macro",n=len(g),programs=g.cluster_id.nunique(),series=len(st),**st[FIELDS].mean().to_dict()))
        series.append(st.assign(dataset=name))
        cc=program_table(g);progs.append(cc.assign(dataset=name));cis.append(ci_from_programs(cc).assign(dataset=name))
        for field in ["metal","method","baseline_stratum","time_stratum","ood_stratum"]:
            if field not in g:continue
            for label,h in g.groupby(field):
                strata.append(dict(dataset=name,axis=field,stratum=str(label),**macro(h)))
        report[name]=macro(g)
    pd.DataFrame(rows).to_csv(OUT/"all_evaluation_levels.csv",index=False)
    pd.concat(cis,ignore_index=True).to_csv(OUT/"all_cluster_bootstrap_CI.csv",index=False)
    pd.concat(progs,ignore_index=True).to_csv(OUT/"all_metrics_by_program.csv",index=False)
    pd.concat(series,ignore_index=True).to_csv(OUT/"all_metrics_by_series.csv",index=False)
    pd.DataFrame(strata).to_csv(OUT/"all_stratified_metrics.csv",index=False)
    calibration=[];cal_ci=[];intervals=[];trends=[]
    for name,g in datasets.items():
        if name in ["external_3_families_descriptive","additional_family_Cd","additional_family_As_unseen_method"]:continue
        if name=="formal_P1":
            pieces=[]
            for f in folds:
                h=g[g.cluster_id.eq(f["heldout_cluster"])]
                pieces.append(mc_intervals(h,f,h.vector_id,20260919+f["fold"]-1))
            lev=pd.concat(pieces,ignore_index=True)
        else:
            lev=mc_intervals(g,params,g.vector_id,20260919)
        check=lev[lev.nominal.eq(.9)].set_index("vector_id")
        check=check.loc[g.vector_id]
        assert np.allclose(check.pi90_lower,g.pi90_lower,atol=1e-12)
        assert np.allclose(check.pi90_upper,g.pi90_upper,atol=1e-12)
        for nominal,h in lev.groupby("nominal"):
            calibration.append(dict(dataset=name,nominal=nominal,**macro(h,nominal)))
            cal_ci.append(ci_from_programs(program_table(h,nominal)).assign(dataset=name,nominal=nominal))
        intervals.append(lev.assign(dataset=name))
        trends.append(dict(dataset=name,
            width_vs_elapsed_logtime_spearman=corr(g.pi90_upper-g.pi90_lower,np.log1p(g.time_day)-np.log1p(g.t0),True),
            width_vs_ood_spearman=corr(g.pi90_upper-g.pi90_lower,g.ood_score,True),
            causal_or_calibration_interpretation=False,
            ood_explicitly_in_interval_formula=False))
    pd.DataFrame(calibration).to_csv(OUT/"multilevel_calibration.csv",index=False)
    pd.concat(cal_ci,ignore_index=True).to_csv(OUT/"multilevel_calibration_CI.csv",index=False)
    pd.concat(intervals,ignore_index=True).to_csv(OUT/"multilevel_prediction_intervals.csv",index=False)
    pd.DataFrame(trends).to_csv(OUT/"width_time_ood_associations.csv",index=False)
    # Quality stratification does not invent standard errors from n.
    qs=pd.read_csv(OUT/"quality_support_by_program.csv").set_index("cluster_id")
    quality=[]
    for flag in ["source_time_marginal_mean","uncertainty_reported_components"]:
        h=main.copy()
        h["quality_class"]=h.cluster_id.map(qs[flag])
        if flag=="uncertainty_reported_components":h["quality_class"]=h.quality_class.gt(0)
        for v,g in h.groupby("quality_class"):quality.append(dict(flag=flag,value=str(v),**macro(g)))
    pd.DataFrame(quality).to_csv(OUT/"quality_stratified_performance.csv",index=False)
    # Censoring/selection challenge: the bound is assumed, not an assay LOD.
    nd=pd.read_csv(INP/"N25_010_low_dose_ND_source_table.csv")
    tab=nd.pivot(index="time_day",columns="component",values="value").sort_index()
    f=next(x for x in folds if "N25_010" in x["heldout_cluster"])
    existing=main[main.cluster_id.eq(f["heldout_cluster"])]
    challenge=[]
    for bound in [.01,.05,.10]:
        rng=np.random.default_rng(20261007)
        for draw in range(500):
            arr=tab.copy();arr["Sol_Ex"]=rng.uniform(np.nextafter(0.,1.),bound,len(arr))
            arr["OCd"]=rng.uniform(np.nextafter(0.,1.),bound,len(arr))
            y=np.sqrt(.5)*np.log(arr.Sol_Ex/arr.Res)
            dx=np.log1p(arr.index.to_numpy())
            pred=y.iloc[0]+np.sqrt(.5)*f["beta_alr_mean"]*dx
            err=(pred-y).to_numpy()[1:]
            old=(existing.z_predicted-existing.z_observed).to_numpy()
            challenge.append(dict(assumed_upper_bound_mg_kg=bound,imputation=draw,
                anchor_z=y.iloc[0],mean_observed_z=y.iloc[1:].mean(),
                omitted_series_rmse=np.sqrt(np.mean(err**2)),omitted_series_mae=np.mean(abs(err)),
                augmented_N25_postanchor_n=25,
                augmented_N25_rmse=np.sqrt(np.mean(np.r_[old,err]**2)),
                imputed_omitted_series_direction=np.mean(np.sign(pred[1:]-y.iloc[0])==np.sign(y.iloc[1:]-y.iloc[0]))))
    challenge=pd.DataFrame(challenge)
    challenge.to_csv(OUT/"ND_assumed_bound_challenge_1500.csv",index=False)
    cr=[]
    for bound,g in challenge.groupby("assumed_upper_bound_mg_kg"):
        for field in ["anchor_z","mean_observed_z","omitted_series_rmse","omitted_series_mae","augmented_N25_rmse","imputed_omitted_series_direction"]:
            cr.append(dict(assumed_upper_bound_mg_kg=bound,metric=field,
                           median=g[field].median(),scenario_q025=g[field].quantile(.025),
                           scenario_q975=g[field].quantile(.975),
                           interpretation="500_assumption_based_imputations_not_confidence_interval_or_author_LOD"))
    pd.DataFrame(cr).to_csv(OUT/"ND_assumed_bound_summary.csv",index=False)
    # Actual paired wetland endpoints: no artificial between-program test.
    hist=pd.read_csv(BASE.parent/"wetland/data/wetland_120d_endpoints_historical.csv")
    primary=pd.read_csv(P1/"outputs/bayesian/wetland_120d_primary_predictions.csv")
    paired=[];endmetrics=[]
    for label,g,cols in [("historical_saturating_M0",hist,["m0_direct_120d","persistence_120d","sequential_120d"]),
                         ("six_program_primary",primary,["direct_120d","persistence_120d","sequential_120d"])]:
        errors={name:g[col]-g.observed_120d for name,col in zip(["direct","persistence","sequential"],cols)}
        for name,err in errors.items():
            endmetrics.append(dict(version=label,protocol=name,n=8,independent_programs=1,
                rmse=np.sqrt(np.mean(err**2)),mae=np.mean(abs(err)),bias=err.mean(),
                spearman=corr(g.observed_120d,g[cols[["direct","persistence","sequential"].index(name)]],True)))
        for i,r in g.iterrows():
            paired.append(dict(version=label,series_id=r.series_id,
                direct_error=errors["direct"].iloc[i],persistence_error=errors["persistence"].iloc[i],
                sequential_error=errors["sequential"].iloc[i],
                delta_abs_sequential_minus_persistence=abs(errors["sequential"].iloc[i])-abs(errors["persistence"].iloc[i]),
                delta_squared_sequential_minus_persistence=errors["sequential"].iloc[i]**2-errors["persistence"].iloc[i]**2))
    pd.DataFrame(paired).to_csv(OUT/"120d_paired_endpoint_contrasts.csv",index=False)
    pd.DataFrame(endmetrics).to_csv(OUT/"120d_version_protocol_metrics.csv",index=False)
    # Corrected auxiliary common-P1 comparison (primary fits unchanged).
    import runpy, shutil
    repair=BASE.parent/"auxiliary"
    runpy.run_path(str(repair/"fit_models.py"),run_name="__main__")
    for source,target in [
        ("program_metrics.csv","nested_metrics_by_program.csv"),
        ("paired_differences.csv","nested_paired_cluster_comparisons.csv"),
        ("parameter_support.csv","nested_parameter_support.csv"),
        ("training_covariate_correlations.csv","nested_covariate_correlations.csv")]:
        shutil.copy2(repair/"outputs"/source,OUT/target)
    # Fit-dependent results are assembled only once all cases actually exist.
    sens=[];sens_ci=[]
    for label in ["carbonate_to_labile","exclude_marginal_means","lomo"]:
        file=OUT/f"{label}_predictions.csv"
        if not file.exists():continue
        d=pd.read_csv(file)
        if label=="lomo":
            for metal,g in d.groupby("metal"):
                sens.append(dict(analysis=label,stratum=metal,**macro(g)))
        else:
            sens.append(dict(analysis=label,stratum="all",**macro(d)))
            sens_ci.append(ci_from_programs(program_table(d)).assign(analysis=label))
        for metal,g in d.groupby("metal"):
            if label!="lomo":sens.append(dict(analysis=label,stratum=metal,**macro(g)))
    if sens:pd.DataFrame(sens).to_csv(OUT/"sensitivity_metric_summary.csv",index=False)
    if sens_ci:pd.concat(sens_ci).to_csv(OUT/"sensitivity_cluster_bootstrap_CI.csv",index=False)
    report["intervals_90_exact_reproduction"]=True
    report["additional_family_count"]=1
    report["available_refit_sensitivity_cases"]=sorted({r["analysis"] for r in sens})
    def safe(x):
        if isinstance(x,dict):return {k:safe(v) for k,v in x.items()}
        if isinstance(x,list):return [safe(v) for v in x]
        if isinstance(x,(np.integer,)):return int(x)
        if isinstance(x,(float,np.floating)):return None if not np.isfinite(x) else float(x)
        return x
    (OUT/"final_analysis_summary.json").write_text(json.dumps(safe(report),ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print("Evaluation datasets:",list(datasets))
    print("Additional family:",report["additional_family_all"])

if __name__=="__main__":run()
