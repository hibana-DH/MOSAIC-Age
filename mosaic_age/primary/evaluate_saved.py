"""Reproduce held-out and external predictions from released parameter draws."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
from metrics import cluster_weights, weighted_quantile
from prepare_inputs import scale_and_strata
from p1_bayesian_runtime import prediction, MAIN, SENS
from evaluate_bayesian import reports, external, dump
BASE = Path(__file__).resolve().parent
OUT = BASE / "outputs/bayesian"
OUT.mkdir(parents=True, exist_ok=True)

def prepare():
    d=pd.read_csv(BASE/'outputs/eligible_p1_states.csv')
    rows=[];excluded=[]
    for _,r in d.iterrows():
        p=np.asarray(json.loads(r.closed_fractions_json));roles=np.asarray(json.loads(r.roles_json))
        summed={k:float(p[roles==k].sum()) for k in ['labile','intermediate','stable']}
        if min(summed.values())<=0:
            excluded.append({'vector_id':r.vector_id,'cluster_id':r.cluster_id,'reason':'original_head_requires_positive_L_I_S'});continue
        rec=r.to_dict();rec['component_geometric_z']=r.z_observed
        rec['alr_labile']=float(np.log(summed['labile']/summed['stable']))
        rec['alr_intermediate']=float(np.log(summed['intermediate']/summed['stable']))
        rec['z_observed']=rec['alr_labile']*np.sqrt(.5)
        rec.update({f'summed_{k}':v for k,v in summed.items()});rows.append(rec)
    d=pd.DataFrame(rows).sort_values(['series_id','time_day']).reset_index(drop=True)
    d['z0']=d.groupby('series_id').z_observed.transform('first')
    d['delta_z']=d.z_observed-d.z0
    assert d.groupby('series_id').time_day.nunique().min()>=2
    d.to_csv(OUT/'eligible_role_summed_states.csv',index=False)
    pd.DataFrame(excluded).to_csv(OUT/'original_head_exclusions.csv',index=False)
    dump(OUT/'eligibility_summary.json',{'clusters':int(d.cluster_id.nunique()),'series':int(d.series_id.nunique()),
         'states':len(d),'anchor_states':int(d.is_anchor.sum()),'scored_postanchor_states':int((~d.is_anchor).sum()),
         'response':'sqrt(0.5)*ln(sum_labile_fraction/sum_stable_fraction)',
         'excluded_general_P1_states':len(excluded),'excluded_cluster':'UNIQUE_BP001 (no intermediate role)',
         'general_P1_eligibility':'7 clusters / 96 states /24series; component geometric balance sensitivity'})
    return d

def main():
    states=pd.read_csv(OUT/'eligible_role_summed_states.csv');clusters=sorted(states.cluster_id.unique())
    preds=[];folds=[];gates=[]
    for k,c in enumerate(clusters):
        folder=OUT/f'fold_{k+1}'
        gate=json.loads((folder/'convergence.json').read_text());gates.append(gate['gate_passed'])
        trainstates=states[states.cluster_id.ne(c)];train=trainstates[~trainstates.is_anchor]
        test=states[states.cluster_id.eq(c)&~states.is_anchor].copy()
        test,scale=scale_and_strata(trainstates,train,test)
        p=json.loads((folder/'runtime_parameters.json').read_text('utf-8'))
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
    p=json.loads((OUT/'frozen_runtime_parameters.json').read_text('utf-8'));external(p,states)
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

if __name__ == "__main__":
    prepare()
    main()
