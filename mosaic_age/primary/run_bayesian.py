"""Bivariate hierarchical P1 model with a role-summed balance.

python run_bayesian.py --smoke
python run_bayesian.py
Optional local dependency path: --dependencies /path/to/pymc/site-packages.
The response
definition is made explicit: z = sqrt(1/2)*log(sum(p_L)/sum(p_S)). This differs
from the component-geometric balance when a role has more than one component.
"""
from pathlib import Path
import argparse,os,sys,json,time,hashlib,ast

BASE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--dependencies',default=None)
parser.add_argument('--smoke',action='store_true')
parser.add_argument('--only',default='all',help='all, full, or one-based outer fold number')
args=parser.parse_args()
if args.dependencies and Path(args.dependencies).is_dir():sys.path.insert(0,args.dependencies)
os.environ.setdefault('NUMBA_CACHE_DIR',str(BASE/'outputs/bayesian/numba_cache'))
os.environ.setdefault('PYTENSOR_FLAGS','cxx=,compiledir='+str(BASE/'outputs/bayesian/pytensor_cache').replace('\\', '/'))
import numpy as np
import pandas as pd
import pymc as pm
import arviz as az
import nutpie

OUT=BASE/'outputs/bayesian'
OUT.mkdir(parents=True,exist_ok=True)
SEED=20260919
COORD=('labile_vs_stable','intermediate_vs_stable')

def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf8')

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

def build(d):
    cats={k:sorted(d[k].unique()) for k in ['metal','method','cluster_id']}
    ids={k:d[k].map({s:i for i,s in enumerate(v)}).to_numpy(int) for k,v in cats.items()}
    coords={'observation':np.arange(len(d)),'composition_coordinate':COORD,
       'composition_coordinate_row':COORD,'composition_coordinate_col':COORD,
       'analyte':cats['metal'],'method_unit':cats['method'],'cluster':cats['cluster_id']}
    counts=d.groupby('cluster_id').cluster_id.transform('size').to_numpy(float)
    w=len(d)/(len(cats['cluster_id'])*counts)
    with pm.Model(coords=coords) as model:
        ai=pm.Data('analyte_idx',ids['metal'],dims='observation')
        mi=pm.Data('method_idx',ids['method'],dims='observation')
        ci=pm.Data('cluster_idx',ids['cluster_id'],dims='observation')
        x=pm.Data('log_time',np.log1p(d.time_day.to_numpy(float)),dims='observation')
        y=pm.Data('observed_alr',d[['alr_labile','alr_intermediate']].to_numpy(float),dims=('observation','composition_coordinate'))
        weight=pm.Data('cluster_equal_weight',w,dims='observation')
        alpha=pm.Normal('alpha',0.,1.,dims='composition_coordinate')
        beta=pm.Normal('beta',0.,.5,dims='composition_coordinate')
        sigma_analyte=pm.HalfNormal('sigma_analyte',.5,dims='composition_coordinate')
        analyte_raw=pm.Normal('analyte_raw',0.,1.,dims=('analyte','composition_coordinate'))
        sigma_method=pm.HalfNormal('sigma_method',.5,dims='composition_coordinate')
        method_raw=pm.Normal('method_raw',0.,1.,dims=('method_unit','composition_coordinate'))
        cluster_intercept=pm.Normal('cluster_intercept',0.,.5,dims=('cluster','composition_coordinate'))
        cluster_slope=pm.Normal('cluster_slope',0.,.25,dims=('cluster','composition_coordinate'))
        mu=alpha+analyte_raw[ai]*sigma_analyte+method_raw[mi]*sigma_method+cluster_intercept[ci]+(beta+cluster_slope[ci])*x[:,None]
        pm.Deterministic('expected_alr',mu,dims=('observation','composition_coordinate'))
        chol,corr,stds=pm.LKJCholeskyCov('residual_chol',n=2,eta=2.,sd_dist=pm.HalfNormal.dist(1.),compute_corr=True)
        pm.Deterministic('residual_correlation',corr,dims=('composition_coordinate_row','composition_coordinate_col'))
        distribution=pm.MvNormal.dist(mu=mu,chol=chol)
        pm.Potential('cluster_equal_logistic_normal_likelihood',(weight*pm.logp(distribution,y)).sum())
    return model

def diagnose(trace):
    vars=['alpha','beta','analyte_raw','method_raw','cluster_intercept','cluster_slope','sigma_analyte','sigma_method','residual_chol','residual_chol_corr','residual_chol_stds']
    s=az.summary(trace,var_names=vars,round_to=10)
    finite=s[s.r_hat.notna()]
    diag={'divergences':int(trace.sample_stats.diverging.sum()),'max_rhat':float(finite.r_hat.max()),
          'min_ess_bulk':float(finite.ess_bulk.min()),'min_ess_tail':float(finite.ess_tail.min()),
          'minimum_bfmi':float(np.min(az.bfmi(trace))),
          'chains':int(trace.posterior.sizes['chain']),'draws_per_chain':int(trace.posterior.sizes['draw'])}
    diag['gate_passed']=bool(diag['divergences']==0 and diag['max_rhat']<=1.01 and
             diag['min_ess_bulk']>=400 and diag['min_ess_tail']>=400 and diag['minimum_bfmi']>=.3 and diag['chains']>=4 and diag['draws_per_chain']>=500)
    return s,diag

def runfit(d,name,seed,target_accept=.95):
    if not d.library_role.eq('formal_model').all():
        raise ValueError('Original P1 fitting accepts physically isolated formal_model rows only')
    folder=OUT/name;folder.mkdir(exist_ok=True)
    fingerprint=hashlib.sha256(d[['vector_id','cluster_id','method','metal','library_role','alr_labile','alr_intermediate','time_day']].to_csv(index=False).encode()).hexdigest()
    graph_ast=next(n for n in ast.parse(Path(__file__).read_text(encoding='utf8')).body if isinstance(n,ast.FunctionDef) and n.name=='build')
    graph_hash=hashlib.sha256(ast.dump(graph_ast).encode()).hexdigest()
    tracepath=folder/'posterior.nc'
    if tracepath.exists() and (folder/'fit_manifest.json').exists():
        meta=json.loads((folder/'fit_manifest.json').read_text())
        if meta['input_sha256']==fingerprint and meta.get('model_graph_sha256')==graph_hash and meta['draws']==(100 if args.smoke else 2000) and meta.get('target_accept',.95)==target_accept:
            print('REUSE',name,flush=True);return az.from_netcdf(tracepath)
    started=time.time();model=build(d)
    print('COMPILE',name,len(d),'states',d.cluster_id.nunique(),'clusters',flush=True)
    compiled=nutpie.compile_pymc_model(model,backend='numba')
    print('SAMPLE',name,'elapsed',round(time.time()-started,1),flush=True)
    draws,tune,chains=(100,100,2) if args.smoke else (2000,1000,4)
    trace=nutpie.sample(compiled,draws=draws,tune=tune,chains=chains,cores=chains,seed=seed,target_accept=target_accept,progress_bar=False,save_warmup=True)
    summary,diag=diagnose(trace)
    summary.to_csv(folder/'parameter_summary.csv');dump(folder/'convergence.json',diag)
    # nutpie 0.16.11 attaches dictionaries to InferenceData attributes; newer
    # xarray enforces scalar/string NetCDF attributes. Preserve them as JSON.
    for holder in [trace]+[trace[g] for g in trace.groups()]:
        for key,value in list(holder.attrs.items()):
            if isinstance(value,dict):holder.attrs[key]=json.dumps(value,ensure_ascii=False)
            elif isinstance(value,(bool,np.bool_)):holder.attrs[key]=int(value)
    trace.to_netcdf(tracepath)
    dump(folder/'fit_manifest.json',{'model':'original_P1_2D_ALR_hierarchy_priors_preserved','training_clusters':sorted(d.cluster_id.unique()),
      'n_states':len(d),'input_sha256':fingerprint,'model_graph_sha256':graph_hash,'draws':draws,'tune':tune,'chains':chains,'seed':seed,'target_accept':target_accept,
      'seconds':time.time()-started,'pymc':pm.__version__,'arviz':az.__version__,'nutpie':nutpie.__version__,
      'training_anchors_in_likelihood':True,'heldout_anchors_used_only_in_prediction':True,
      'holdout_or_wetland_used_in_fitting':False,'convergence':diag})
    print('FINISHED',name,json.dumps(diag),'seconds',round(time.time()-started,1),flush=True)
    return trace

def main():
    d=prepare();clusters=sorted(d.cluster_id.unique())
    if args.smoke:
        runfit(d[d.cluster_id.ne(clusters[0])],'smoke',SEED);return
    for k,c in enumerate(clusters):
        if args.only not in ['all',str(k+1)]:continue
        runfit(d[d.cluster_id.ne(c)],f'fold_{k+1}',SEED+k)
    if args.only in ['all','full']:runfit(d,'full_fit',SEED+100)

if __name__=='__main__':main()
