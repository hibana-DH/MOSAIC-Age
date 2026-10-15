"""Rebuild composition eligibility and training-only evaluation strata."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from metrics import cluster_weights, weighted_quantile, json_safe
BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs"
OUT.mkdir(exist_ok=True)

def dump(path, value):
    path.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False), "utf-8")

def eligibility():
    v=pd.read_csv(BASE/'inputs/formal_p1_vectors_frozen.csv',keep_default_na=False)
    r=pd.read_csv(BASE/'inputs/formal_p1_source_components_frozen.csv',keep_default_na=False,low_memory=False).set_index('record_id')
    eligible=[];audit=[];provenance=[]
    for j,row in v.iterrows():
        rid=f'P1V-{j+1:04d}'; reason=[]
        rec={'vector_id':rid,'source_vector_row':j+2,'cluster_id':row.experiment_cluster_id,
             'source_status':row.status,'study_unit_id':row.study_unit_id,
             'method':row.method_family,'metal':row.canonical_analyte}
        if row.library_role!='formal_model': reason.append('not_formal_development')
        if str(row.risk_direction_allowed).lower()!='true': reason.append('role_mapping_not_allowed')
        if not row.status.startswith('success'): reason.append(row.status)
        try:
            fractions=np.asarray(json.loads(row.closed_fractions_json),float)
            roles=np.asarray(json.loads(row.roles_json))
            if len(fractions)!=len(roles) or not np.all(fractions>0) or not np.isclose(fractions.sum(),1):
                reason.append('not_positive_closed_composition')
            labile=fractions[roles=='labile'];stable=fractions[roles=='stable']
            if 'unknown' in roles or len(labile)==0 or len(stable)==0: reason.append('unresolved_role_balance')
            z=np.sqrt(len(labile)*len(stable)/(len(labile)+len(stable)))*(np.log(labile).mean()-np.log(stable).mean()) if len(labile) and len(stable) else np.nan
            stored=float(row.risk_balance)
            if not np.isclose(z,stored,atol=1e-10): reason.append('stored_balance_mismatch')
        except (TypeError,ValueError,ZeroDivisionError,IndexError):
            reason.append('balance_unavailable');z=np.nan
        try:
            t=float(row.time_day)
            if not np.isfinite(t) or t<0: reason.append('calendar_time_unavailable')
        except ValueError: reason.append('calendar_time_unavailable');t=np.nan
        ids=json.loads(row.source_record_ids_json) if row.source_record_ids_json else []
        if not ids or any(i not in r.index for i in ids): reason.append('source_component_missing');source=pd.DataFrame()
        else: source=r.loc[ids]
        arms=sorted(set(source.arm_id.astype(str))) if len(source) else []
        if len(arms)!=1: reason.append('ambiguous_arm_provenance')
        arm=arms[0] if len(arms)==1 else ''
        if len(source) and set(source.experiment_cluster_id)!={row.experiment_cluster_id}: reason.append('cluster_provenance_mismatch')
        rec.update(arm_id=arm,time_day=t if np.isfinite(t) else None,eligible_initial=not reason,
                   reason=';'.join(sorted(set(reason))) if reason else 'eligible_pending_longitudinal_gate')
        audit.append(rec)
        if reason: continue
        series='|'.join([row.experiment_cluster_id,row.study_unit_id,arm,row.method_family,row.canonical_analyte])
        eligible.append({**rec,'library_role':'formal_model','series_id':series,'z_observed':float(z),
                         'closure_status':row.status,'closure_ratio':row.closure_ratio,
                         'source_record_ids_json':json.dumps(ids),
                         'roles_json':row.roles_json,'closed_fractions_json':row.closed_fractions_json})
        for i in ids:
            s=r.loc[i]
            provenance.append({'vector_id':rid,'record_id':i,'paper_id':s.paper_id,'doi':s.doi,
                               'arm_id':s.arm_id,'source_locator':s.source_locator,
                               'source_asset_id':s.source_asset_id,'source_sha256':s.source_sha256,
                               'value':s.value,'unit':s.unit,'component':s.component})
    a=pd.DataFrame(audit); d=pd.DataFrame(eligible)
    if d.duplicated(['series_id','time_day']).any(): raise AssertionError('Duplicate series-time compositions need explicit adjudication')
    usable=d.groupby('series_id').time_day.nunique(); usable=usable[usable.ge(2)].index
    removed=d[~d.series_id.isin(usable)].vector_id
    a.loc[a.vector_id.isin(removed),['eligible_initial','reason']]=[False,'fewer_than_two_valid_times']
    d=d[d.series_id.isin(usable)].sort_values(['series_id','time_day']).reset_index(drop=True)
    d['t0']=d.groupby('series_id').time_day.transform('min')
    d['z0']=d.groupby('series_id').z_observed.transform('first')
    d['is_anchor']=d.time_day.eq(d.t0)
    d['x']=np.log1p(d.time_day)-np.log1p(d.t0)
    d['delta_z']=d.z_observed-d.z0
    d['domain']='P1_FRACTION_COMPOSITION'
    a.loc[a.eligible_initial,'reason']='eligible'
    a.to_csv(OUT/'eligibility_audit_all_vectors.csv',index=False)
    d.to_csv(OUT/'eligible_p1_states.csv',index=False)
    pd.DataFrame(provenance).to_csv(OUT/'eligible_component_provenance.csv',index=False)
    counts={'candidate_vectors':len(v),'eligible_states':len(d),'anchor_states':int(d.is_anchor.sum()),
            'scored_postanchor_states':int((~d.is_anchor).sum()),'series':d.series_id.nunique(),
            'clusters':d.cluster_id.nunique(),'methods':d.method.nunique(),'metals':sorted(d.metal.unique()),
            'maximum_time_day':float(d.time_day.max()),'minimum_time_day':float(d.time_day.min()),
            'excluded_statuses':a.loc[~a.eligible_initial,'reason'].value_counts().to_dict(),
            'closure_status_counts':d.closure_status.value_counts().to_dict()}
    dump(OUT/'eligibility_summary.json',counts)
    cluster=d.groupby('cluster_id').agg(states=('vector_id','size'),series=('series_id','nunique'),
       postanchor=('is_anchor',lambda s:int((~s).sum())),methods=('method',lambda s:';'.join(sorted(set(s)))),
       metals=('metal',lambda s:';'.join(sorted(set(s)))),time_min=('time_day','min'),time_max=('time_day','max'))
    cluster.to_csv(OUT/'eligible_cluster_registry.csv')
    return d,counts

def scale_and_strata(train_states,train,test):
    test=test.copy(); w=cluster_weights(train_states)
    iq=weighted_quantile(train_states.z_observed,w,[.25,.75]); iqr=float(iq[1]-iq[0])
    if iqr<=1e-12: raise ValueError('Training response IQR cannot support normalized errors')
    mean=float(np.average(train_states.z_observed,weights=w))
    sd=float(np.sqrt(np.average((train_states.z_observed-mean)**2,weights=w)))
    test['train_iqr']=iqr;test['train_sd']=sd
    # Baseline strata use one anchor per series, equal total weight per cluster.
    anc=train_states[train_states.is_anchor];wa=cluster_weights(anc)
    bcut=weighted_quantile(anc.z0,wa,[1/3,2/3])
    wt=cluster_weights(train)
    tcut=weighted_quantile(train.time_day,wt,[1/3,2/3])
    test['baseline_stratum']=np.where(test.z0<=bcut[0],'lower',np.where(test.z0<=bcut[1],'middle','upper'))
    test['time_stratum']=np.where(test.time_day<=tcut[0],'early',np.where(test.time_day<=tcut[1],'middle','late'))
    # Numerical-support score over known z0 and requested absolute log-calendar time.
    med=[];scale=[]
    for values in [train.z0,np.log1p(train.time_day)]:
        q=weighted_quantile(values,wt,[.25,.5,.75]);med.append(float(q[1]));scale.append(max(float(q[2]-q[0]),1e-12))
    train_score=np.maximum(abs(train.z0-med[0])/scale[0],abs(np.log1p(train.time_day)-med[1])/scale[1])
    thresh=float(weighted_quantile(train_score,wt,.95))
    test['ood_score']=np.maximum(abs(test.z0-med[0])/scale[0],abs(np.log1p(test.time_day)-med[1])/scale[1])
    test['ood_stratum']=np.where(test.ood_score>thresh,'beyond_training95','within_training95')
    test['method_unseen']=~test.method.isin(train.method)
    test['metal_unseen']=~test.metal.isin(train.metal)
    return test,{'response_iqr':iqr,'response_sd':sd,'baseline_tercile_cuts':list(bcut),
                 'time_tercile_cuts_days':list(tcut),'ood_medians':med,'ood_iqrs':scale,
                 'ood_train95_cut':thresh,'threshold_source':'outer_training_clusters_only'}

if __name__ == "__main__":
    states, counts = eligibility()
    print(json.dumps(counts, indent=2))
