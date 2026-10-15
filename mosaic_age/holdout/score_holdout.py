"""Score soil-specific P1 holdouts with a frozen formal-only runtime; never fit.

Run after rebuild_holdout.py and the formal P1 fit: python score_holdout.py
Only prediction_inputs_without_future_outcomes.csv is passed to the runtime.
"""
from pathlib import Path
import hashlib,json,sys
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent;OUT=BASE/'outputs';SRC=BASE/'source_data'
sys.path.insert(0,str(BASE.parent/'primary'))
from p1_bayesian_runtime import prediction, MAIN, SENS
TOL=1e-12
def corr(a,b,rank=False):
 a=np.asarray(a,float);b=np.asarray(b,float)
 if len(a)<2 or np.ptp(a)<TOL or np.ptp(b)<TOL:return None
 if rank:a=pd.Series(a).rank().to_numpy();b=pd.Series(b).rank().to_numpy()
 return float(np.corrcoef(a,b)[0,1])
def metrics(g):
 e=(g.predicted-g.observed).to_numpy(float);lo=g.lower_90.to_numpy(float);hi=g.upper_90.to_numpy(float);y=g.observed.to_numpy(float)
 w=hi-lo;s=w+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)
 sign=lambda x:np.where(np.abs(x)<=TOL,0,np.sign(x))
 return {'n':len(g),'rmse':float(np.sqrt(np.mean(e*e))),'mae':float(np.mean(np.abs(e))),'bias':float(np.mean(e)),'coverage_90':float(np.mean((lo<=y)&(y<=hi))),'mean_width_90':float(w.mean()),'median_width_90':float(np.median(w)),'interval_score_90':float(s.mean()),'direction_agreement':float(np.mean(sign(g.predicted-g.anchor)==sign(g.observed-g.anchor))),'pearson':corr(y,g.predicted),'spearman':corr(y,g.predicted,True),'delta_pearson':corr(y-g.anchor,g.predicted-g.anchor),'delta_spearman':corr(y-g.anchor,g.predicted-g.anchor,True)}
def grouped(g,keys):
 rows=[]
 for names,h in g.groupby(keys,sort=True,dropna=False):
  if not isinstance(names,tuple):names=(names,)
  rows.append(dict(zip(keys,names))|metrics(h))
 return pd.DataFrame(rows)
def avg(table):
 cols=[c for c in table if c in ['rmse','mae','bias','coverage_90','mean_width_90','median_width_90','interval_score_90','direction_agreement','pearson','spearman','delta_pearson','delta_spearman']]
 return {c:None if pd.to_numeric(table[c],errors='coerce').notna().sum()==0 else float(pd.to_numeric(table[c],errors='coerce').mean()) for c in cols}
def main():
 params_path=SRC/'frozen_primary_runtime_parameters.json'
 params=json.loads(params_path.read_text(encoding='utf-8'))
 inputs=pd.read_csv(OUT/'prediction_inputs_without_future_outcomes.csv',keep_default_na=False)
 assert 'observed' not in inputs and 'delta_observed' not in inputs
 assert (inputs.time>inputs.anchor_time).all()
 states=pd.read_csv(OUT/'holdout_states.csv',keep_default_na=False)
 predictions=[];summary_rows=[];bycluster=[];byseries=[];strata=[]
 for mode in [MAIN,SENS]:
  mean,lo,hi=prediction(params,inputs.time,inputs.anchor,inputs.anchor_time,inputs.state_id.tolist(),mode=mode)
  out=inputs.copy();out['predicted']=mean;out['lower_90']=lo;out['upper_90']=hi;out['model']=mode
  # Outcomes are merged only after predictions have been generated.
  out=out.merge(states[['state_id','observed','delta_observed','doi','source_record_ids_json','independent_total_status']],on='state_id',validate='one_to_one')
  out['error']=out.predicted-out.observed;out['width_90']=out.upper_90-out.lower_90
  out['covered_90']=(out.lower_90<=out.observed)&(out.observed<=out.upper_90)
  out['interval_score_90']=out.width_90+20*np.maximum(out.lower_90-out.observed,0)+20*np.maximum(out.observed-out.upper_90,0)
  out['interval_type']='posterior_summary_normal_MC_4000' if mode==MAIN else 'posterior_plus_new_cluster_slope_MC_8000'
  out['anchor_uncertainty']='conditioned_on_fixed_observed_anchor'
  out['is_anchor']=False;out['primary_evaluation']=True
  predictions.append(out)
  cc=grouped(out,['cluster']);cc['model']=mode;bycluster.append(cc)
  ss=grouped(out,['cluster','series_id']);ss['model']=mode;byseries.append(ss)
  for level,result in [('point_pooled',metrics(out)),('cluster_macro',avg(cc)),('series_macro',avg(ss)),('cluster_macro_after_series_macro',avg(ss.groupby('cluster').mean(numeric_only=True).reset_index()))]:
   summary_rows.append({'model':mode,'aggregation':level,'n':len(out),'series':out.series_id.nunique(),'clusters':out.cluster.nunique()}|result)
  for axis in ['metal','method','time']:
   for value,h in out.groupby(axis):
    strata.append({'model':mode,'axis':axis,'stratum':str(value),'n':len(h),'series':h.series_id.nunique(),'clusters':h.cluster.nunique()}|avg(grouped(h,['cluster'])))
 # Persistence is a point comparator only; do not manufacture a prediction interval.
 prim=predictions[0]
 pe=prim.anchor-prim.observed
 persistence={'point_rmse':float(np.sqrt(np.mean(pe**2))),'point_mae':float(np.mean(abs(pe))),'cluster_macro_rmse':float(prim.assign(err=pe).groupby('cluster').err.apply(lambda e:np.sqrt(np.mean(e**2))).mean()),'cluster_macro_mae':float(prim.assign(err=pe).groupby('cluster').err.apply(lambda e:np.mean(abs(e))).mean()),'intervals':'not_constructed'}
 pd.concat(predictions,ignore_index=True).to_csv(OUT/'holdout_revised_predictions.csv',index=False,encoding='utf-8-sig')
 pd.concat(bycluster,ignore_index=True).to_csv(OUT/'holdout_metrics_by_cluster.csv',index=False,encoding='utf-8-sig')
 pd.concat(byseries,ignore_index=True).to_csv(OUT/'holdout_metrics_by_series.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(summary_rows).to_csv(OUT/'holdout_metric_summary.csv',index=False,encoding='utf-8-sig')
 pd.DataFrame(strata).to_csv(OUT/'holdout_interval_strata.csv',index=False,encoding='utf-8-sig')
 # Fixed-prediction cluster resampling is descriptive with two clusters; retain multiplicity.
 table=bycluster[0];rng=np.random.default_rng(20260919);indices=rng.integers(0,len(table),size=(2000,len(table)))
 ci=[]
 for field in ['rmse','mae','bias','coverage_90','mean_width_90','interval_score_90','direction_agreement']:
  draws=table[field].to_numpy()[indices].mean(axis=1);lo,hi=np.quantile(draws,[.025,.975])
  ci.append({'metric':field,'estimate':float(table[field].mean()),'lower_95':lo,'upper_95':hi,'bootstrap_draws':2000,'clusters':len(table),'status':'descriptive_two_cluster_resampling_not_general_calibration'})
 pd.DataFrame(ci).to_csv(OUT/'holdout_cluster_bootstrap_descriptive.csv',index=False,encoding='utf-8-sig')
 # Interface-level leakage check: scoring labels are inaccessible to prediction, and
 # recomputation from the same allowed input is exact even after labels are permuted.
 check=states.copy();is_future=check.state_id.isin(inputs.state_id)
 check.loc[is_future,'observed']=check.loc[is_future,'observed'].iloc[::-1].to_numpy()
 check.loc[is_future,'delta_observed']=check.loc[is_future,'observed']-check.loc[is_future,'anchor']
 check_inputs=inputs[['state_id']].merge(check[inputs.columns],on='state_id',validate='one_to_one')
 pd.testing.assert_frame_equal(inputs,check_inputs[inputs.columns],check_dtype=False)
 m2,l2,u2=prediction(params,check_inputs.time,check_inputs.anchor,check_inputs.anchor_time,check_inputs.state_id.tolist(),mode=MAIN)
 unchanged=bool(np.array_equal(m2,prim.predicted)&np.array_equal(l2,prim.lower_90)&np.array_equal(u2,prim.upper_90))
 report={'status':'scored_frozen_formal_model_only','input_rows':len(inputs),'series':inputs.series_id.nunique(),'clusters':inputs.cluster.nunique(),'model':MAIN,'response':'role_summed_P1_balance_sqrt0.5_ln_PL_over_PS','source_parameters':params_path.relative_to(BASE.parent).as_posix(),'source_parameter_sha256':hashlib.sha256(params_path.read_bytes()).hexdigest(),'beta_alr_mean':params['beta_alr_mean'],'beta_alr_sd':params['beta_alr_sd'],'sigma_alr_mean':params['sigma_alr_mean'],'primary_cluster_macro':next(r for r in summary_rows if r['model']==MAIN and r['aggregation']=='cluster_macro'),'primary_point_pooled':next(r for r in summary_rows if r['model']==MAIN and r['aggregation']=='point_pooled'),'persistence':persistence,'future_outcome_permutation_leaves_predictions_exactly_unchanged':unchanged,'holdout_used_for_fitting':False,'anchors_scored':0,'interval_limitations':['Anchors treated as fixed observed values; unreported measurement error excluded','Primary is posterior-summary MC and omits joint posterior dependence and new cluster slope','New-cluster slope sensitivity does not fully condition cluster effects on anchors','Two programs support descriptive external assessment, not universal calibration'],'historical_independence':'DOI/cluster non-overlap verified; no blanket claim that all historical model selection was untouched by any external audit'}
 assert unchanged
 (OUT/'holdout_analysis_summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
