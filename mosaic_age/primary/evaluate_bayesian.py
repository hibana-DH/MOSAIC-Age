"""Evaluate actual Bayesian fold refits and frozen external applications.

The main predictive rule uses the released posterior-summary
approximation (4000 normal slope/residual draws); it is not labeled a full
posterior predictive distribution. A separate new-cluster-slope sensitivity
uses posterior draws and the original Normal(0, .25) random-slope distribution.
"""
from pathlib import Path
import sys,json,hashlib
BASE=Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from metrics import metrics,cluster_weights,weighted_quantile,finite_mean,finite_ci,json_safe
from prepare_inputs import scale_and_strata
from p1_bayesian_runtime import prediction,MAIN,SENS
OUT=BASE/'outputs/bayesian'
METRICS=['rmse','mae','bias','coverage90','width90','interval_score90','nrmse_iqr_train','nmae_iqr_train','direction_agreement','spearman_rho','spearman_change_rho']

def dump(p,v):p.write_text(json.dumps(json_safe(v),ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')

def parameters(trace):
    beta=trace.posterior.beta.sel(composition_coordinate='labile_vs_stable').values.flatten()
    sigma=trace.posterior.residual_chol_stds.values[:,:,0].flatten()
    return {'beta_alr_mean':float(beta.mean()),'beta_alr_sd':float(beta.std(ddof=1)),
            'sigma_alr_mean':float(sigma.mean()),'beta_balance_mean':float(beta.mean()*np.sqrt(.5)),
            'beta_alr_equal_tail95':np.quantile(beta,[.025,.975]).tolist(),
            'beta_samples':beta.tolist(),'sigma_samples':sigma.tolist()}

def reports(pred):
    rows=[];sr=[];pooled=[]
    for name,g in pred.groupby('model'):
        pooled.append({'model':name,'level':'record_pooled','clusters':g.cluster_id.nunique(),**metrics(g)})
        for c,h in g.groupby('cluster_id'):rows.append({'model':name,'cluster_id':c,**metrics(h)})
        for s,h in g.groupby('series_id'):sr.append({'model':name,'cluster_id':h.cluster_id.iloc[0],'series_id':s,**metrics(h)})
    cm=pd.DataFrame(rows);sm=pd.DataFrame(sr);summ=[]
    for name,g in cm.groupby('model'):
        summ.append({'model':name,'level':'cluster_macro','n':int(g.n.sum()),'clusters':len(g),**g[METRICS].mean().to_dict()})
        h=sm[sm.model.eq(name)]
        summ.append({'model':name,'level':'series_macro','n':int(h.n.sum()),'clusters':len(g),**h[METRICS].mean().to_dict()})
        summ.append({'model':name,'level':'series_balanced_within_cluster','n':int(h.n.sum()),'clusters':len(g),**h.groupby('cluster_id')[METRICS].mean().mean().to_dict()})
    valid_counts=[]
    for name,g in cm.groupby('model'):
        for m,ncol in [('direction_agreement','direction_valid_n'),('spearman_rho','spearman_valid_n'),('spearman_change_rho','spearman_change_valid_n')]:
            valid_counts.append({'model':name,'metric':m,'valid_clusters':int(g[m].notna().sum()),'total_clusters':len(g),'valid_record_pairs':int(g[ncol].sum()),'aggregation':'arithmetic_mean_over_estimable_cluster_metrics'})
    pd.DataFrame(valid_counts).to_csv(OUT/'direction_rank_valid_counts.csv',index=False)
    cm.to_csv(OUT/'loco_metrics_by_cluster.csv',index=False);sm.to_csv(OUT/'loco_metrics_by_series.csv',index=False)
    summary=pd.DataFrame(pooled+summ);summary.to_csv(OUT/'loco_metric_summary.csv',index=False)
    clusters=sorted(cm.cluster_id.unique());rng=np.random.default_rng(20260919)
    indices=rng.integers(0,len(clusters),size=(2000,len(clusters)))
    ci=[];draws={};estimates={}
    for name,g in cm.groupby('model'):
        vals=g.set_index('cluster_id').loc[clusters,METRICS].to_numpy(float)
        draws[name]=finite_mean(vals[indices],axis=1);estimates[name]=finite_mean(vals,axis=0)
        for j,m in enumerate(METRICS):
            (low,high),valid_b=finite_ci(draws[name][:,j]);ci.append({'model':name,'metric':m,'estimate':estimates[name][j],
              'ci95_lower':low,'ci95_upper':high,'replicates':2000,'estimable_replicates':valid_b,'valid_clusters':int(np.isfinite(vals[:,j]).sum()),'type':'fixed_prediction_complete_cluster_percentile_CI'})
    diff=draws[MAIN]-draws['persistence']
    for j,m in enumerate(METRICS):
        (low,high),valid_b=finite_ci(diff[:,j]);ci.append({'model':'main_minus_persistence','metric':m,
           'estimate':estimates[MAIN][j]-estimates['persistence'][j],'ci95_lower':low,'ci95_upper':high,
           'replicates':2000,'estimable_replicates':valid_b,'type':'paired_fixed_prediction_complete_cluster_percentile_CI'})
    pd.DataFrame(ci).to_csv(OUT/'cluster_bootstrap_CI.csv',index=False)
    pd.DataFrame(indices,columns=[f'draw_{j+1}' for j in range(len(clusters))]).to_csv(OUT/'cluster_bootstrap_indices.csv',index=False)
    strata=[]
    for axis in ['baseline_stratum','time_stratum','method','metal','ood_stratum']:
        for level,g in pred[pred.model.eq(MAIN)].groupby(axis):
            vals=pd.DataFrame([metrics(h) for _,h in g.groupby('cluster_id')])
            strata.append({'axis':axis,'stratum':level,'n':len(g),'clusters':g.cluster_id.nunique(),'series':g.series_id.nunique(),**vals[METRICS].mean().to_dict()})
    pd.DataFrame(strata).to_csv(OUT/'loco_one_axis_interval_strata.csv',index=False)
    scale_rows=[]
    for (name,c),g in pred.groupby(['model','cluster_id']):
        err=(g.z_predicted-g.z_observed).to_numpy(float)
        for label,column in [('IQR','train_iqr'),('SD','train_sd')]:
            den=g[column].to_numpy(float)
            scale_rows.append({'model':name,'cluster_id':c,'denominator':label,
               'nrmse':float(np.sqrt(np.mean((err/den)**2))),
               'nmae':float(np.mean(abs(err)/den))})
    scale_frame=pd.DataFrame(scale_rows)
    scale_frame.to_csv(OUT/'normalization_sensitivity_by_cluster.csv',index=False)
    scale_frame.groupby(['model','denominator'])[['nrmse','nmae']].mean().reset_index().to_csv(OUT/'normalization_sensitivity_summary.csv',index=False)
    return summary

def external(p,states):
    d=pd.read_csv(BASE/'inputs/wetland_40_states.csv').rename(columns={'analyte':'metal','time_days':'time_day','observed_model_scale':'z_observed'})
    d=d[['series_id','series_label','metal','nominal_input_mg_L','time_day','z_observed']].sort_values(['series_id','time_day'])
    d['z0']=d.groupby('series_id').z_observed.transform('first');d['t0']=0.;d['is_anchor']=d.time_day.eq(0)
    d['cluster_id']='WETLAND_SINGLE_EXPERIMENTAL_PROGRAM';d['model']=MAIN
    keys=d.series_id+'|'+d.time_day.astype(str)
    d['z_predicted'],d['pi90_lower'],d['pi90_upper']=prediction(p,d.time_day,d.z0,d.t0,keys)
    d['persistence']=d.z0
    q=weighted_quantile(states.z_observed,cluster_weights(states),[.25,.75]);d['train_iqr']=q[1]-q[0]
    d.to_csv(OUT/'wetland_40_primary_predictions.csv',index=False)
    e=pd.read_csv(BASE/'inputs/wetland_120d_observations.csv')[['series_id','series_label','analyte','nominal_input_mg_L','baseline_value','observed_60d','observed_120d']].copy()
    e['direct_120d'],e['direct_lower90'],e['direct_upper90']=prediction(p,120.,e.baseline_value,0.,e.series_id+'|direct120')
    e['sequential_120d'],e['sequential_lower90'],e['sequential_upper90']=prediction(p,120.,e.observed_60d,60.,e.series_id+'|seq120')
    e['persistence_120d']=e.observed_60d;e['model_increment_60_120d']=p['beta_balance_mean']*(np.log1p(120)-np.log1p(60))
    e['model']=MAIN;e['anchor_error_propagated']=False
    e.to_csv(OUT/'wetland_120d_primary_predictions.csv',index=False)
    result=[]
    for label,g in [('all40_descriptive',d),('postanchor32_primary',d[~d.is_anchor]),('endpoint8_primary',d[d.time_day.eq(60)])]:
        for model,col in [(MAIN,'z_predicted'),('persistence','persistence')]:
            h=g.copy();h['z_predicted']=h[col];m=metrics(h)
            if model=='persistence':
                for key in ['coverage90','width90','interval_score90']:m[key]=None
            m.update(model=model,subset=label,clusters=1,series=h.series_id.nunique(),
               pearson_r=float(h.z_observed.corr(h.z_predicted)),spearman_rho=float(h.z_observed.rank().corr(h.z_predicted.rank())),
               direction_agreement=float(np.mean(np.where(abs(h.z_observed-h.z0)<=1e-8,0,np.sign(h.z_observed-h.z0))==np.where(abs(h.z_predicted-h.z0)<=1e-8,0,np.sign(h.z_predicted-h.z0)))))
            result.append(m)
    for name,col,lo,hi in [('direct','direct_120d','direct_lower90','direct_upper90'),('sequential','sequential_120d','sequential_lower90','sequential_upper90'),('persistence60','persistence_120d',None,None)]:
        h=pd.DataFrame({'z_observed':e.observed_120d,'z_predicted':e[col],'pi90_lower':e[lo] if lo else np.nan,'pi90_upper':e[hi] if hi else np.nan,'train_iqr':q[1]-q[0]})
        m=metrics(h)
        if lo is None:
            for key in ['coverage90','width90','interval_score90']:m[key]=None
        m.update(model=name,subset='120d_endpoint8',clusters=1,series=8,pearson_r=float(h.z_observed.corr(h.z_predicted)),spearman_rho=float(h.z_observed.rank().corr(h.z_predicted.rank())))
        result.append(m)
    pd.DataFrame(result).to_csv(OUT/'wetland_primary_metric_summary.csv',index=False)

def main():
    import arviz as az
    states=pd.read_csv(OUT/'eligible_role_summed_states.csv');clusters=sorted(states.cluster_id.unique())
    preds=[];folds=[];gates=[]
    for k,c in enumerate(clusters):
        folder=OUT/f'fold_{k+1}'
        gate=json.loads((folder/'convergence.json').read_text());gates.append(gate['gate_passed'])
        trainstates=states[states.cluster_id.ne(c)];train=trainstates[~trainstates.is_anchor]
        test=states[states.cluster_id.eq(c)&~states.is_anchor].copy()
        test,scale=scale_and_strata(trainstates,train,test)
        trace=az.from_netcdf(folder/'posterior.nc');p=parameters(trace)
        dump(folder/'runtime_parameters.json',p)
        for mode in [MAIN,SENS]:
            h=test.copy();h['z_predicted'],h['pi90_lower'],h['pi90_upper']=prediction(p,h.time_day,h.z0,h.t0,h.vector_id,mode=mode,seed=20260919+k)
            h['model']=mode;h['fold']=k+1;h['fitted_beta_balance']=p['beta_balance_mean'];preds.append(h)
        h=test.copy();h['model']='persistence';h['fold']=k+1;h['z_predicted']=h.z0
        # Train-only empirical point-benchmark intervals, not an original Bayesian model.
        w=cluster_weights(train);low,high=weighted_quantile(train.delta_z,w,[.05,.95])
        h['pi90_lower']=h.z0+low;h['pi90_upper']=h.z0+high;preds.append(h)
        folds.append({'fold':k+1,'heldout_cluster':c,'training_clusters':sorted(trainstates.cluster_id.unique()),
          'training_states':len(trainstates),'test_postanchor_n':len(test),'scale_and_strata':scale,
          'beta_alr_mean':p['beta_alr_mean'],'beta_alr_sd':p['beta_alr_sd'],'sigma_alr_mean':p['sigma_alr_mean'],
          'full_graph_refit':True,'test_cluster_in_likelihood':False,'test_anchors_in_likelihood':False,'convergence':gate})
    pred=pd.concat(preds,ignore_index=True);pred.to_csv(OUT/'p1_loco_predictions.csv',index=False)
    dump(OUT/'fold_manifest.json',folds);summary=reports(pred)
    if '--loco-only' in sys.argv:
        print(summary[summary.level.eq('cluster_macro')].to_string(index=False))
        return
    full=az.from_netcdf(OUT/'full_fit/posterior.nc');p=parameters(full);external(p,states)
    fullgate=json.loads((OUT/'full_fit/convergence.json').read_text());gates.append(fullgate['gate_passed'])
    dump(OUT/'frozen_runtime_parameters.json',p)
    dump(OUT/'analysis_summary.json',{'all_convergence_gates_passed':all(gates),'counts':json.loads((OUT/'eligibility_summary.json').read_text()),
       'posterior_beta_alr_mean':p['beta_alr_mean'],'posterior_beta_alr_sd':p['beta_alr_sd'],
       'posterior_sigma_alr_mean':p['sigma_alr_mean'],'full_fit_convergence':fullgate,
       'loco_summary':summary.to_dict(orient='records'),'primary_prediction':'4000 posterior-summary Normal draws; no new-cluster slope',
       'new_cluster_sensitivity':'8000 full-posterior draws with Normal(0,.25) new-cluster slope; fixed observed anchor',
       'anchor_measurement_error_propagated':False,'exposure_adjustment_in_primary_P1_refit':False})
    print(summary[summary.level.eq('cluster_macro')].to_string(index=False))
    if not all(gates):print('CAUTION: convergence gate failure retained; inference not automatically accepted.')

if __name__=='__main__':main()
