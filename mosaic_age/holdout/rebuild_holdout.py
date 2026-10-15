"""Rebuild two archived P1 holdout programs without pooling distinct soil materials.

No model is fitted here. Inputs are frozen source rows and the original role crosswalk.
Run with Python, NumPy and pandas: python rebuild_holdout.py
"""
from pathlib import Path
import json,hashlib,re
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent; SRC=BASE/'source_data'; OUT=BASE/'outputs'
OUT.mkdir(exist_ok=True)
KEYS=['experiment_cluster_id','method_domain_id','material','base_treatment','canonical_analyte']
def clean_doi(v):
 return str(v).strip().lower().replace('https://doi.org/','').replace('http://doi.org/','')
def key_id(prefix,vals):return prefix+'-'+hashlib.sha256(json.dumps(list(vals),ensure_ascii=False).encode()).hexdigest()[:20]
def build():
 raw=pd.read_csv(SRC/'holdout_selected_raw.csv',keep_default_na=False,low_memory=False)
 cw=json.loads((SRC/'fixed_role_crosswalk.json').read_text(encoding='utf-8'))
 raw['component']='';raw['base_treatment']=''
 for ix,r in raw.iterrows():
  if r.method_domain_id=='P1_improved_seven_step_fractionation':
   base,sep,component=str(r.treatment).rpartition('|')
   if not sep:raise ValueError('Missing explicit fraction suffix')
  else:
   base=str(r.treatment);m=re.search(r'component\s+(EX1|CB2|FM3|OB4|RS5)\b',str(r.source_locator))
   if not m:raise ValueError('Missing explicit Tessier component source locator')
   component=m.group(1)
  if component not in cw[r.method_domain_id]:raise ValueError('Component not in frozen crosswalk')
  raw.at[ix,'component']=component;raw.at[ix,'base_treatment']=base
 raw['time']=pd.to_numeric(raw.evaluation_time_day,errors='coerce')
 raw['value']=pd.to_numeric(raw.numeric_value,errors='coerce')
 rows=[]
 for key,g in raw.groupby(KEYS+['time'],dropna=False,sort=True):
  result=dict(zip(KEYS+['time'],key));method=result['method_domain_id'];mapping=cw[method]
  expected=list(mapping);found=g.component.tolist();fails=[]
  if set(found)!=set(expected):fails.append('incomplete_component_set')
  if len(found)!=len(set(found)):fails.append('duplicate_component_requires_review')
  if g.value.isna().any() or (g.value<=0).any():fails.append('nonpositive_or_missing_component')
  if not np.isfinite(result['time']) or result['time']<0:fails.append('invalid_calendar_time')
  if g.unit_original.nunique()!=1:fails.append('mixed_source_units')
  result.update({'series_id':key_id('HOLD-SER',key[:-1]),'state_id':key_id('HOLD-STATE',key),'method':method,'cluster':result['experiment_cluster_id'],'metal':result['canonical_analyte'],'source_record_ids_json':json.dumps(sorted(g.source_record_id.astype(str)),ensure_ascii=False),'source_locators_json':json.dumps(sorted(g.source_locator.unique()),ensure_ascii=False),'doi':'|'.join(sorted(set(g.doi.map(clean_doi)))),'unit_original':'|'.join(sorted(g.unit_original.unique())),'component_count':len(g),'failure_reason':'|'.join(fails),'component_eligible':not fails,'independent_total_status':'reported_percent_total_components' if g.unit_original.astype(str).str.contains('percent_total').all() else 'no_independent_total'})
  if not fails:
   values={c:float(g.loc[g.component.eq(c),'value'].iloc[0]) for c in expected}
   total=sum(values.values());props={c:v/total for c,v in values.items()};pools={r:sum(props[c] for c in expected if mapping[c]==r) for r in ['labile','intermediate','stable']}
   if any(v<=0 for v in pools.values()):
    result['component_eligible']=False;result['failure_reason']='nonpositive_role_pool'
   else:
    L=[props[c] for c in expected if mapping[c]=='labile'];R=[props[c] for c in expected if mapping[c]=='stable']
    result.update({'component_values_json':json.dumps(values),'roles_json':json.dumps(mapping),'raw_component_sum':total,'p_L':pools['labile'],'p_I':pools['intermediate'],'p_S':pools['stable'],'alr_LS':float(np.log(pools['labile']/pools['stable'])),'alr_IS':float(np.log(pools['intermediate']/pools['stable'])),'observed':float(np.sqrt(.5)*np.log(pools['labile']/pools['stable'])),'z_component_sensitivity':float(np.sqrt(len(L)*len(R)/(len(L)+len(R)))*(np.log(L).mean()-np.log(R).mean()))})
  rows.append(result)
 states=pd.DataFrame(rows)
 for sid,g in states.groupby('series_id'):
  valid=g[g.component_eligible].sort_values('time')
  if valid.empty:continue
  anchor=valid.iloc[0];t0=float(anchor.time);z0=float(anchor.observed)
  states.loc[g.index,'anchor_time']=t0;states.loc[g.index,'anchor']=z0
  states.loc[g.index,'anchor_state_id']=anchor.state_id
  states.loc[g.index,'anchor_source_ids_json']=anchor.source_record_ids_json
  states.loc[g.index,'is_anchor']=np.isclose(g.time,t0)
  states.loc[g.index,'has_explicit_0d_anchor']=bool(np.isclose(t0,0))
  states.loc[g.index,'post_anchor_eligible']=g.component_eligible & (g.time>t0)
  states.loc[g.index,'series_has_future_observation']=bool((valid.time>t0).any())
  if not (valid.time>t0).any():states.loc[g.index,'failure_reason']=states.loc[g.index,'failure_reason'].astype(str).apply(lambda s:(s+'|' if s else '')+'no_post_anchor_observation')
 states['delta_observed']=states.observed-states.anchor
 states.to_csv(OUT/'holdout_states.csv',index=False,encoding='utf-8-sig')
 raw.to_csv(OUT/'holdout_components_with_identity.csv',index=False,encoding='utf-8-sig')
 states.loc[states.post_anchor_eligible, ['state_id','series_id','cluster','method','metal','material','base_treatment','time','anchor_time','anchor','anchor_state_id']].to_csv(OUT/'prediction_inputs_without_future_outcomes.csv',index=False,encoding='utf-8-sig')
 selected=states[states.post_anchor_eligible]
 formal=pd.read_csv(SRC/'formal_registry_for_overlap.csv',keep_default_na=False)
 fd=set(formal.doi.map(clean_doi));hd=set(raw.doi.map(clean_doi));overlap=sorted((fd&hd)-{''})
 fc=set(formal.experiment_cluster_id);hc=set(raw.experiment_cluster_id)
 report={'raw_component_rows':len(raw),'states':len(states),'series':states.series_id.nunique(),'clusters':states.cluster.nunique(),'component_eligible_states':int(states.component_eligible.sum()),'known_anchors_in_all_series':int(states.is_anchor.sum()),'post_anchor_states':len(selected),'post_anchor_series':selected.series_id.nunique(),'post_anchor_clusters':selected.cluster.nunique(),'explicit_0d_anchor_scored_series':selected[selected.has_explicit_0d_anchor].series_id.nunique(),'failures':states.failure_reason.value_counts().to_dict(),'by_cluster':{},'source_DOIs':sorted(hd),'formal_holdout_DOI_overlap':overlap,'formal_holdout_cluster_overlap':sorted(fc&hc),'known_anchor_excluded':bool(not selected.is_anchor.any()),'future_outcomes_in_prediction_input':False,'identity_keys':KEYS,'correction':'Distinct soil materials retained; missing study_unit_id does not permit pooling soils as replicates. Component duplicates fail instead of silent median collapse.','response':'z=sqrt(0.5)*ln(sum_labile_proportions/sum_stable_proportions)','component_ILR_retained_as_sensitivity_only':True}
 for c,g in states.groupby('cluster'):
  q=g[g.post_anchor_eligible]
  report['by_cluster'][c]={'states':len(g),'series':g.series_id.nunique(),'post_anchor_states':len(q),'post_anchor_series':q.series_id.nunique(),'materials':sorted(g.material.unique())}
 assert not overlap and not(fc&hc)
 assert (selected.time>selected.anchor_time).all()
 assert states.state_id.is_unique
 (OUT/'eligibility_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__':build()
