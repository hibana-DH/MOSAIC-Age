"""Pure-NumPy frozen P1 prediction; fitting and external outcomes are unavailable here."""
import hashlib
import numpy as np

MAIN='hierarchical_p1_summary_runtime'
SENS='posterior_new_cluster_slope_sensitivity'

def prediction(p,times,anchors,anchor_times,ids, *, mode=MAIN,seed=20260919):
    """Return mean, lower90, upper90 for role-summed balance.

    Primary mode is the archived posterior-summary runtime approximation.
    `anchors` are fixed observed balances, t/t0 are calendar days. No exposure
    adjustment, future outcomes, fitted cluster effect, or anchor uncertainty is
    used. The sensitivity includes posterior draws and a new random slope but
    does not perform full joint conditioning of random effects on an anchor.
    """
    t,z0,t0=np.broadcast_arrays(np.asarray(times,float),np.asarray(anchors,float),np.asarray(anchor_times,float))
    if np.any(t<t0) or np.any(t0<0):raise ValueError('Require t>=t0>=0')
    if len(ids)!=t.size:raise ValueError('One stable sample identifier is required per prediction')
    dx=np.log1p(t)-np.log1p(t0);point=z0+np.sqrt(.5)*p['beta_alr_mean']*dx
    lo=[];hi=[];sig=np.asarray(p['sigma_samples']);bet=np.asarray(p['beta_samples'])
    for key,x,b in zip(ids,dx.reshape(-1),z0.reshape(-1)):
        s=int.from_bytes(hashlib.sha256(f'{seed}|{mode}|{key}'.encode()).digest()[:8],'little')
        rng=np.random.default_rng(s)
        if mode==MAIN:
            draws=b+np.sqrt(.5)*(rng.normal(p['beta_alr_mean'],p['beta_alr_sd'],4000)*x+rng.normal(0,p['sigma_alr_mean'],4000))
        elif mode==SENS:
            j=rng.integers(0,len(bet),size=8000)
            draws=b+np.sqrt(.5)*((bet[j]+rng.normal(0,.25,8000))*x+rng.normal(0,sig[j],8000))
        else:raise ValueError('Unknown interval policy')
        lower,upper=np.quantile(draws,[.05,.95]);lo.append(lower);hi.append(upper)
    return point,np.asarray(lo).reshape(t.shape),np.asarray(hi).reshape(t.shape)
