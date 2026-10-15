"""Scalar leave-one-program-out reconstruction and prospective-eligibility audit.

The unchanged empirical baseline is refit after holding out each of the 35
archived experimental programs. Domains remain separate for native-scale
evaluation. Future-endpoint-normalized B2 shape outcomes are retrospective only.
"""
from __future__ import annotations
import json
import hashlib
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from baseline_core.model import fit_hierarchical_baseline, predict_one, ModelBundle
from baseline_core.evaluation_contract import evaluation_time_day

BASE=Path(__file__).resolve().parent
INPUT=BASE/'inputs'
OUT=BASE/'outputs'
OUT.mkdir(exist_ok=True)
FOLDS=OUT/'fold_models'
FOLDS.mkdir(exist_ok=True)
ANCHOR_TYPES={'positive_lrr','within_series_lrr','inventory_remaining_lrr_plus_loss_fraction','inventory_remaining_lrr'}

def bool_column(values,name):
    mapping={'true':True,'1':True,'yes':True,'false':False,'0':False,'no':False,'':False,'nan':False,'none':False}
    text=values.astype(str).str.strip().str.lower()
    unknown=set(text.unique())-set(mapping)
    if unknown:raise ValueError(f'Unknown Boolean values in {name}: {unknown}')
    return text.map(mapping).astype(bool)

def json_save(path,payload):
    path.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def eligible(frame):
    return frame[~frame.training_excluded & frame.effect_model_eligible & frame.normalized_value.notna() & frame.evaluation_time_day.notna()].copy()

def scale(frame):
    if frame.empty:return np.nan,np.nan
    y=frame.normalized_value.to_numpy(float)
    w=1/frame.groupby('experiment_cluster_id').experiment_cluster_id.transform('size').to_numpy(float)
    sort=np.argsort(y,kind='stable');y=y[sort];w=w[sort]/w.sum();cdf=np.cumsum(w)
    q=y[np.searchsorted(cdf,[.25,.75],side='left').clip(0,len(y)-1)]
    iqr=float(q[1]-q[0]);mean=float(np.sum(w*y));sd=float(np.sqrt(np.sum(w*(y-mean)**2)))
    return (iqr if iqr>1e-12 else np.nan),(sd if sd>1e-12 else np.nan)

def score(frame):
    e=frame.predicted.to_numpy(float)-frame.observed.to_numpy(float)
    y=frame.observed.to_numpy(float);lo=frame.lower_90.to_numpy(float);hi=frame.upper_90.to_numpy(float)
    width=hi-lo;iscore=width+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)
    q=frame.train_iqr.to_numpy(float);s=frame.train_sd.to_numpy(float)
    def scaled(which,fn):
        good=np.isfinite(which)&(which>1e-12)
        return fn(e[good]/which[good]) if good.any() else np.nan
    return {'n':len(frame),'rmse':float(np.sqrt(np.mean(e*e))),'mae':float(np.mean(abs(e))),
      'bias':float(np.mean(e)),'coverage90':float(np.mean((y>=lo)&(y<=hi))),
      'mean_width90':float(np.mean(width)),'mean_interval_score90':float(np.mean(iscore)),
      'nrmse_iqr_train':scaled(q,lambda x:float(np.sqrt(np.mean(x*x)))),
      'nmae_iqr_train':scaled(q,lambda x:float(np.mean(abs(x)))),
      'nrmse_sd_train':scaled(s,lambda x:float(np.sqrt(np.mean(x*x)))),
      'nmae_sd_train':scaled(s,lambda x:float(np.mean(abs(x)))),
      'n_iqr_estimable':int(np.isfinite(q).sum())}

def summarize(pred,scope):
    good=pred[pred.prediction_status.isin(['PREDICTED','NEAR_OOD']) & pred.predicted.notna()].copy()
    rows=[]; seriesrows=[]
    for (dom,norm,cluster),g in good.groupby(['superdomain','normalization_subtype','experiment_cluster_id']):
        row=score(g);row.update(scope=scope,superdomain=dom,normalization_subtype=norm,cluster_id=cluster);rows.append(row)
        for sid,s in g.groupby('series_id'):
            sr=score(s);sr.update(scope=scope,superdomain=dom,normalization_subtype=norm,cluster_id=cluster,series_id=sid);seriesrows.append(sr)
    cm=pd.DataFrame(rows); sm=pd.DataFrame(seriesrows)
    cm.to_csv(OUT/f'{scope}_cluster_metrics.csv',index=False)
    sm.to_csv(OUT/f'{scope}_series_metrics.csv',index=False)
    sums=[];bootrows=[]
    if not cm.empty:
        for (dom,norm),g in cm.groupby(['superdomain','normalization_subtype']):
            clusters=sorted(g.cluster_id);g=g.set_index('cluster_id').loc[clusters]
            rng=np.random.default_rng(20260919)
            draws=rng.integers(0,len(g),size=(2000,len(g)))
            for metric in ['rmse','mae','bias','coverage90','mean_width90','mean_interval_score90','nrmse_iqr_train','nmae_iqr_train','nrmse_sd_train','nmae_sd_train']:
                vals=g[metric].to_numpy(float);finite=np.isfinite(vals)
                point=float(vals[finite].mean()) if finite.any() else np.nan
                sampled=vals[draws];counts=np.isfinite(sampled).sum(axis=1)
                boots=np.divide(np.nansum(sampled,axis=1),counts,out=np.full(2000,np.nan),where=counts>0)
                ci=np.nanquantile(boots,[.025,.975]) if finite.any() and len(g)>=2 else [np.nan,np.nan]
                sums.append(dict(scope=scope,superdomain=dom,normalization_subtype=norm,metric=metric,estimate=point,
                    ci95_low=ci[0],ci95_high=ci[1],n_records=int(g.n.sum()),n_clusters=len(g),
                    n_metric_estimable_clusters=int(finite.sum()),aggregation='arithmetic_mean_of_within_cluster_metric',bootstrap_reps=2000))
                for i,val in enumerate(boots):bootrows.append(dict(scope=scope,superdomain=dom,normalization_subtype=norm,metric=metric,replicate=i,value=val))
    summary=pd.DataFrame(sums);summary.to_csv(OUT/f'{scope}_domain_cluster_equal_summary.csv',index=False)
    pd.DataFrame(bootrows).to_csv(OUT/f'{scope}_cluster_bootstrap_draws.csv',index=False)
    # Equal series weighting within each experimental cluster is a sensitivity.
    if not sm.empty:
        cs=sm.groupby(['scope','superdomain','normalization_subtype','cluster_id']).agg(
          n_series=('series_id','size'),rmse_series_equal=('rmse','mean'),mae_series_equal=('mae','mean')).reset_index()
        cs.to_csv(OUT/f'{scope}_cluster_series_equal_sensitivity.csv',index=False)
    return summary

def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reuse-fit-snapshots',action='store_true',help='Rescore a matching input snapshot without repeating unchanged fits')
    args=parser.parse_args()
    formalpath=INPUT/'baseline_training_records.csv'
    if args.reuse_fit_snapshots:
        prior=json.loads((OUT/'analysis_summary.json').read_text(encoding='utf-8'))
        if prior['source_sha256']!=hashlib.sha256(formalpath.read_bytes()).hexdigest():
            raise ValueError('Cannot reuse fits after changing the source snapshot')
    formal=pd.read_csv(formalpath,low_memory=False)
    for c in ['training_excluded','effect_model_eligible']:formal[c]=bool_column(formal[c],c)
    assert formal.derived_record_id.is_unique
    if formal.library_role.eq('independent_holdout').any():raise ValueError('Holdout contamination in supplied formal table')
    formal['normalized_value']=pd.to_numeric(formal.normalized_value,errors='coerce')
    formal['evaluation_time_day']=formal.apply(lambda row:evaluation_time_day(row)[0],axis=1)
    # Metadata-only normalization audit; no future observations enter predictors.
    reference_times=formal.groupby('source_record_id').evaluation_time_day.first()
    formal['reference_time_day']=formal.reference_record_id.map(reference_times)
    formal['uses_known_initial_reference']=formal.normalization_subtype.isin(ANCHOR_TYPES)
    synthetic=formal.uses_known_initial_reference & formal.reference_time_day.isna()
    series_earliest=formal.groupby('series_id').evaluation_time_day.transform('min')
    formal['reference_anchor_time_basis']=np.where(formal.reference_time_day.notna(),'source_id_link','not_used')
    formal.loc[synthetic,'reference_time_day']=series_earliest[synthetic]
    formal.loc[synthetic,'reference_anchor_time_basis']='earliest_series_state_for_synthetic_median_reference'
    formal['is_initial_reference_input']=formal.uses_known_initial_reference & (
        formal.source_record_id.eq(formal.reference_record_id) |
        (formal.evaluation_time_day.eq(formal.reference_time_day) & formal.reference_time_day.notna()))
    formal['future_endpoint_normalization']=formal.normalization_subtype.eq('endpoint_scaled_shape')
    archive=pd.read_csv(INPUT/'archived_scalar_predictions.csv')
    assert len(archive)==1690 and archive.experiment_cluster_id.nunique()==35
    ids=archive.derived_record_id.tolist();f=formal.set_index('derived_record_id')
    missing=set(ids)-set(f.index)
    if missing:raise ValueError(f'Unmatched archived IDs: {missing}')
    target=f.loc[ids].reset_index()
    target['prospective_scope_eligible']=~target.future_endpoint_normalization & ~target.is_initial_reference_input
    target['scope_exclusion_reason']=np.select([target.future_endpoint_normalization,target.is_initial_reference_input],['future_endpoint_scaled_retrospective_shape','known_initial_reference_input'],default='eligible_for_prospective_evaluation')
    target.to_csv(OUT/'archived_1690_record_scope_audit.csv',index=False)
    eligible_full=eligible(formal)
    manifests=[];records=[];prospective=[]
    for fold,cluster in enumerate(sorted(archive.experiment_cluster_id.unique()),1):
        train=formal[~formal.experiment_cluster_id.eq(cluster)].copy()
        test=target[target.experiment_cluster_id.eq(cluster)].copy()
        assert not train.experiment_cluster_id.eq(cluster).any()
        bundle=ModelBundle.from_dict(json.loads((FOLDS/f'fold_{fold:02d}.json').read_text(encoding='utf-8'))) if args.reuse_fit_snapshots else fit_hierarchical_baseline(train,min_clusters=2)
        train_eligible=eligible(train)
        model_payload=bundle.to_dict()
        json_save(FOLDS/f'fold_{fold:02d}.json',model_payload)
        # B2 prospective reporting cannot use endpoint-normalized training shapes.
        strict_b2=None
        if test.superdomain.eq('B2_CUMULATIVE_OUTPUT').any():
            b2train=train[~train.normalization_subtype.eq('endpoint_scaled_shape')].copy()
            strict_b2=ModelBundle.from_dict(json.loads((FOLDS/f'fold_{fold:02d}_prospective_B2.json').read_text(encoding='utf-8'))) if args.reuse_fit_snapshots else fit_hierarchical_baseline(b2train,min_clusters=2)
            json_save(FOLDS/f'fold_{fold:02d}_prospective_B2.json',strict_b2.to_dict())
        manifest={'fold':fold,'heldout_cluster':cluster,'test_records':len(test),
          'training_input_records':len(train),'training_input_clusters':int(train.experiment_cluster_id.nunique()),
          'training_cluster_ids':sorted(train.experiment_cluster_id.dropna().astype(str).unique().tolist()),
          'training_record_ids_sha256':hashlib.sha256('\n'.join(sorted(train.derived_record_id)).encode()).hexdigest(),
          'fit_training_records':bundle.training_records,'fit_training_clusters':bundle.training_clusters,
          'fit_exclusions':bundle.exclusions,'heldout_training_overlap':False,'min_training_clusters_per_domain':2}
        manifests.append(manifest)
        for _,row in test.iterrows():
            subgroup=train_eligible[train_eligible.superdomain.eq(row.superdomain)&train_eligible.normalization_subtype.eq(row.normalization_subtype)]
            iqr,sd=scale(subgroup)
            base={'derived_record_id':row.derived_record_id,'experiment_cluster_id':cluster,'series_id':row.series_id,
                'superdomain':row.superdomain,'canonical_analyte':row.canonical_analyte,'normalization_subtype':row.normalization_subtype,
                'observed':float(row.normalized_value),'time_day':row.evaluation_time_day,'train_iqr':iqr,'train_sd':sd,
                'train_scale_clusters':int(subgroup.experiment_cluster_id.nunique()),'train_scale_records':len(subgroup),
                'is_initial_reference_input':bool(row.is_initial_reference_input),
                'future_endpoint_normalization':bool(row.future_endpoint_normalization),
                'prospective_scope_eligible':bool(row.prospective_scope_eligible),'scope_exclusion_reason':row.scope_exclusion_reason,
                'fold':fold,'method_family':row.method_family}
            prediction=predict_one(bundle,row,allow_out_of_domain=True)
            output={**base,**prediction,'predicted':prediction.get('mean',np.nan)}
            records.append(output)
            if row.prospective_scope_eligible:
                if row.superdomain=='B2_CUMULATIVE_OUTPUT':
                    pr=predict_one(strict_b2,row,allow_out_of_domain=True)
                    prospective.append({**base,**pr,'predicted':pr.get('mean',np.nan),'training_policy':'matching_initial_inventory_basis_excludes_endpoint_shape'})
                else:prospective.append({**output,'training_policy':'original_domain_fit_without_heldout_program'})
        print(f'Fold {fold}/35: {cluster}; {len(test)} archived states',flush=True)
    exact=pd.DataFrame(records);pro=pd.DataFrame(prospective)
    exact.to_csv(OUT/'reconstructed_archived_predictions.csv',index=False)
    pro.to_csv(OUT/'prospective_predictions_and_failures.csv',index=False)
    pro[pro.predicted.isna()].to_csv(OUT/'prospective_prediction_failures.csv',index=False)
    json_save(OUT/'fold_manifest.json',manifests)
    compare=archive.merge(exact,on='derived_record_id',suffixes=('_archived','_refit'),validate='one_to_one')
    diffs={}
    for column in ['observed','predicted','sd','lower_90','upper_90']:
        e=compare[column+'_refit']-compare[column+'_archived'];diffs[column]=float(e.abs().max())
        compare[column+'_difference']=e
    compare[['derived_record_id','experiment_cluster_id_archived']+[c+'_difference' for c in diffs]].to_csv(OUT/'archive_reproduction_differences.csv',index=False)
    summarize(exact,'retrospective_inventory')
    summarize(pro,'prospective')
    scope_counts=target.groupby(['superdomain','normalization_subtype','scope_exclusion_reason']).agg(records=('derived_record_id','size'),clusters=('experiment_cluster_id','nunique')).reset_index()
    scope_counts.to_csv(OUT/'scope_counts.csv',index=False)
    report={'archived_evaluation_records':1690,'archived_evaluation_clusters':35,'archived_domains':sorted(target.superdomain.unique().tolist()),
       'training_input_records':len(formal),'training_input_clusters':int(formal.experiment_cluster_id.nunique()),
       'source_sha256':hashlib.sha256(formalpath.read_bytes()).hexdigest(),'reconstruction_max_absolute_differences':diffs,
       'reconstruction_matches_at_1e_9':all(v<1e-9 for v in diffs.values()),
       'future_endpoint_shape_records_retrospective_only':int(target.future_endpoint_normalization.sum()),
       'initial_reference_input_records':int(target.is_initial_reference_input.sum()),
       'prospective_scope_rows':len(pro),'prospective_predicted_rows':int(pro.predicted.notna().sum()),
       'prospective_predicted_clusters':int(pro.loc[pro.predicted.notna(),'experiment_cluster_id'].nunique()),
       'prospective_rejected_rows':int(pro.predicted.isna().sum()),'bootstrap_reps':2000,
       'raw_cross_domain_pooled_metric_computed':False,
       'B2_policy':'reported_initial_basis evaluated only with same-basis training; only two development clusters, so each LOCO training fold falls below min_clusters=2',
       'interval_method':'analytic_normal_predictive_mean_plus_or_minus_1.64485362695_sd',
       'bootstrap_target':'fixed_LOCO_cluster_metric_evaluation_not_training_refit'}
    json_save(OUT/'analysis_summary.json',report)
    print(json.dumps(report,ensure_ascii=False),flush=True)

if __name__=='__main__':run()
