"""Program weights, scoring and finite-value summaries."""
import numpy as np
import pandas as pd

def weighted_quantile(v, w, q):
    v=np.asarray(v,float); w=np.asarray(w,float)
    ix=np.argsort(v,kind='stable'); v=v[ix]; w=w[ix]
    # Linearly interpolate the cumulative normalized-weight empirical CDF.
    return np.interp(q, np.cumsum(w)/w.sum(), v)

def cluster_weights(frame):
    return 1.0/frame.groupby('cluster_id').cluster_id.transform('size').to_numpy(float)

def metrics(frame):
    y=frame.z_observed.to_numpy(float); p=frame.z_predicted.to_numpy(float)
    lo=frame.pi90_lower.to_numpy(float); hi=frame.pi90_upper.to_numpy(float)
    e=p-y; widths=hi-lo
    def rho(a,b):
        valid=np.isfinite(a)&np.isfinite(b)
        aa=np.asarray(a)[valid];bb=np.asarray(b)[valid]
        if len(aa)<2 or np.unique(aa).size<2 or np.unique(bb).size<2:
            return float('nan'),0
        return float(pd.Series(aa).rank(method='average').corr(pd.Series(bb).rank(method='average'))),int(len(aa))
    state_rho,state_n=rho(y,p)
    direction=float('nan');direction_n=0;change_rho=float('nan');change_n=0
    if 'z0' in frame:
        z0=frame.z0.to_numpy(float);observed_change=y-z0;predicted_change=p-z0
        valid=np.isfinite(observed_change)&np.isfinite(predicted_change)
        direction_n=int(valid.sum())
        if direction_n:
            a=np.where(abs(observed_change[valid])<=1e-8,0,np.sign(observed_change[valid]))
            b=np.where(abs(predicted_change[valid])<=1e-8,0,np.sign(predicted_change[valid]))
            direction=float(np.mean(a==b))
        change_rho,change_n=rho(observed_change,predicted_change)
    return {'n':int(len(y)),'rmse':float(np.sqrt(np.mean(e**2))),
            'mae':float(np.mean(abs(e))),'bias':float(np.mean(e)),
            'coverage90':float(np.mean((y>=lo)&(y<=hi))),
            'width90':float(np.mean(widths)),
            'interval_score90':float(np.mean(widths+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0))),
            'nrmse_iqr_train':float(np.sqrt(np.mean((e/frame.train_iqr.to_numpy(float))**2))) if 'train_iqr' in frame else None,
            'nmae_iqr_train':float(np.mean(abs(e)/frame.train_iqr.to_numpy(float))) if 'train_iqr' in frame else None,
            'direction_agreement':direction,'direction_valid_n':direction_n,
            'spearman_rho':state_rho,'spearman_valid_n':state_n,
            'spearman_change_rho':change_rho,'spearman_change_valid_n':change_n}

def finite_mean(a,axis=0):
    a=np.asarray(a,float); n=np.isfinite(a).sum(axis=axis)
    total=np.nansum(a,axis=axis)
    return np.divide(total,n,out=np.full(np.shape(total),np.nan),where=n>0)

def finite_ci(a):
    a=np.asarray(a,float);a=a[np.isfinite(a)]
    return (np.quantile(a,[.025,.975]).tolist(),int(len(a))) if len(a) else ([None,None],0)

def json_safe(value):
    if isinstance(value,dict):return {k:json_safe(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [json_safe(v) for v in value]
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.integer):return int(value)
    if isinstance(value,np.bool_):return bool(value)
    return value
