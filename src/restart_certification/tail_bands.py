from restart_certification.paths import RESULTS
"""Established Berk-Jones/Owen bands with explicit finite-M calibration error.

This module implements an established separately calibrated global
tail-sensitive comparator, not a new confidence-band construction.
"""
from pathlib import Path
import json,math
import numpy as np
from scipy.special import xlogy
from scipy.stats import binom
from .core import bernoulli_kl,design_matrix,success_probabilities,certify
ROOT=Path(__file__).resolve().parents[2]


def bj_uniform_statistic(ordered):
    """sup_p n KL(G_n(p),p), using BOTH limits at every uniform order statistic."""
    u=np.asarray(ordered,float)
    if u.ndim!=2 or np.any(u<=0) or np.any(u>=1) or np.any(np.diff(u,axis=1)<0):
        raise ValueError('Expected rows of ordered uniforms strictly between zero and one')
    n=u.shape[1];j=np.arange(n+1,dtype=float)
    entropy=xlogy(j,j/n)+xlogy(n-j,(n-j)/n)
    lu=np.log(u);lv=np.log1p(-u);right=np.arange(1,n+1,dtype=float)
    a=entropy[1:]-right*lu-(n-right)*lv
    left=right-1
    b=entropy[:-1]-left*lu-(n-left)*lv
    return np.maximum(a.max(axis=1),b.max(axis=1))


def simulate_bj(n,reps,rng,batch=128):
    values=[]
    for start in range(0,reps,batch):
        size=min(batch,reps-start)
        # Normalized independent exponential spacings give exact ordered uniforms.
        e=rng.exponential(size=(size,n+1));c=np.cumsum(e,axis=1)
        u=c[:,:-1]/c[:,[-1]]
        values.append(bj_uniform_statistic(u))
    return np.concatenate(values)


def conservative_rank(reps,tail,error):
    """1-based rank r with Pr[Bin(M,1-tail)>=r] <= error."""
    if reps<1 or not 0<tail<1 or not 0<error<1:raise ValueError('Invalid calibration parameters')
    rank=int(binom.isf(error,reps,1-tail))+1
    if rank>reps:raise ValueError('Increase calibration replications')
    assert binom.sf(rank-1,reps,1-tail)<=error*(1+1e-8)
    return rank


def calibrate(config,out):
    c=config['bj_calibration'];delta=config['delta'];eta=c['total_error'];tail=delta-eta
    if not 0<eta<delta:raise ValueError('Calibration error must be allocated from delta')
    out.mkdir(parents=True,exist_ok=True);records=[];raw={}
    for n in c['sample_sizes']:
        rng=np.random.default_rng(np.random.SeedSequence([c['seed'],n,0]))
        values=simulate_bj(n,c['replications'],rng)
        rank=conservative_rank(c['replications'],tail,eta/len(c['sample_sizes']))
        critical=float(np.nextafter(np.partition(values,rank-1)[rank-1],np.inf))
        vrng=np.random.default_rng(np.random.SeedSequence([c['seed'],n,1]))
        validation=simulate_bj(n,c['validation_replications'],vrng)
        record=dict(n=n,critical=critical,rank=rank,calibration_replications=len(values),conditional_tail_target=tail,per_n_calibration_error=eta/len(c['sample_sizes']),binomial_rank_failure_bound=float(binom.sf(rank-1,len(values),1-tail)),independent_validation_coverage=float(np.mean(validation<=critical)),validation_replications=len(validation))
        records.append(record);raw[f'n{n}_calibration']=values;raw[f'n{n}_validation']=validation
        print(f'Berk-Jones calibration n={n}: critical={critical:.6f}, check coverage={record["independent_validation_coverage"]:.4f}',flush=True)
    info=dict(method='two-sided global Berk-Jones/Owen',delta=delta,total_calibration_error=eta,guarantee='With probability >=1-eta over calibration, all stored thresholds have conditional coverage >=1-(delta-eta). For each independent pilot sample, unconditional failure <=delta. This does not assert joint coverage over all pilot replications.',config=c,thresholds=records)
    (out/'bj_calibration.json').write_text(json.dumps(info,indent=2));np.savez_compressed(out/'bj_calibration_samples.npz',**raw)
    return info


def critical_value(n):
    record=json.loads((RESULTS/'main'/'bj_calibration.json').read_text())
    return next(r['critical'] for r in record['thresholds'] if r['n']==n)


def radius_intervals(phat,n,critical):
    x=np.asarray(phat,float)
    if n<=0 or critical<=0 or np.any(~np.isfinite(x)) or np.any((x<0)|(x>1)):raise ValueError('Invalid KL-radius parameters')
    radius=critical/n;lo=np.zeros_like(x);hi=x.copy()
    for _ in range(52):
        mid=(lo+hi)/2;outside=bernoulli_kl(x,mid)>radius
        lo=np.where(outside,mid,lo);hi=np.where(outside,hi,mid)
    lower=lo;lo=x.copy();hi=np.ones_like(x)
    for _ in range(52):
        mid=(lo+hi)/2;outside=bernoulli_kl(x,mid)>radius
        hi=np.where(outside,mid,hi);lo=np.where(outside,lo,mid)
    return lower,hi


def bj_bands(phat,n,critical=None):
    low,up=radius_intervals(phat,n,critical_value(n) if critical is None else critical)
    return np.maximum.accumulate(low,axis=-1),np.minimum.accumulate(up[...,::-1],axis=-1)[...,::-1]


def select(phat,n,policies,grid,delta=.05,method='cp'):
    if method!='bj':return certify(phat,n,policies,grid,delta,method)
    # Frozen calibration is for the declared confidence level; do not silently
    # reuse these values for another alpha or another sample size.
    if delta!=.05:raise ValueError('Berk-Jones table is calibrated at delta=.05')
    low,up=bj_bands(phat,n);matrix=design_matrix(policies,grid)
    pl=success_probabilities(low,matrix);pu=success_probabilities(up,matrix)
    gains=pl-pu[..., [0]];gains[...,0]=0.;candidate=np.argmax(gains,axis=-1)
    best=np.take_along_axis(gains,candidate[...,None],axis=-1)[...,0]
    selected=np.where(best>1e-12,candidate,0)
    chosen=np.take_along_axis(pl,selected[...,None],axis=-1)[...,0]
    return dict(selected=selected,gain_lower=best,lower=pl,upper=pu,regret_upper=np.maximum(0,pu.max(axis=-1)-chosen),cdf_lower=low,cdf_upper=up)
