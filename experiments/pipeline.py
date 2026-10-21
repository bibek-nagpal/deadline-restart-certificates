from restart_certification.paths import RESULTS
from restart_certification.paths import INSTANCE
"""Matched comparison, finite power, and independent solver evaluation."""
import csv,json,time,hashlib
from pathlib import Path
import numpy as np
from scipy.stats import binom,beta
from restart_certification.core import *
from restart_certification.tail_bands import select,radius_intervals,critical_value
from restart_certification.models import MODELS
from restart_certification.experiments import write_csv,wilson
from restart_certification.exact_comparison import expected_cost
from restart_certification.solver import compile_solver,execute,cdf
ROOT=Path(__file__).resolve().parents[1];OUT=RESULTS/'main'
def read(p):return list(csv.DictReader(p.open(newline='',encoding='utf-8')))

def comparison(config):
    old=json.loads((ROOT/'experiments/configs/base.json').read_text())
    rows=read(RESULTS/'exact/benchmark_summary.csv'); costs=read(RESULTS/'exact/pilot_costs.csv')
    (OUT/'trials').mkdir(exist_ok=True)
    for model in MODELS:
        for n in old['sample_sizes']:
            raw=np.load(RESULTS/'base/trials'/f'{model.name}_n{n}.npz')
            grid=raw['grid'];x=np.cumsum(raw['query_counts'][:,:-1],axis=1)/n;b=len(x);added={}
            for c in old['overheads']:
                ps=policy_family(old['deadline'],c,old['cutoff_step']);matrix=design_matrix(ps,grid)
                truth=success_probabilities(model.cdf(grid),matrix);oracle=int(np.argmax(truth))
                r=select(x,n,ps,grid,config['delta'],'bj');sel=r['selected'];p=truth[sel]
                harm=p<truth[0]-1e-10;regret=truth.max()-p
                covered=np.all((truth>=r['lower']-1e-12)&(truth<=r['upper']+1e-12),axis=1)
                violated=(sel!=0)&(r['gain_lower']>p-truth[0]+1e-12);hlo,hhi=wilson(int(harm.sum()),b)
                rows.append(dict(model=model.name,n=n,overhead=c,method='bj',replications=b,query_count=len(grid),policy_count=len(ps),no_restart_probability=float(truth[0]),oracle_probability=float(truth[oracle]),oracle_policy=ps[oracle].name,mean_probability=float(p.mean()),mean_gain=float((p-truth[0]).mean()),mean_regret=float(regret.mean()),regret_mcse=float(regret.std(ddof=1)/np.sqrt(b)),restart_rate=float((sel!=0).mean()),harmful_count=int(harm.sum()),harmful_rate=float(harm.mean()),harmful_wilson_low=hlo,harmful_wilson_high=hhi,simultaneous_coverage=float(covered.mean()),certificate_violation_count=int(violated.sum()),mean_pilot_cost=float(raw['pilot_cost'].mean()),mean_pilot_deadline_equivalents=float(raw['pilot_cost'].mean()/old['deadline']),mean_gain_lower=float(r['gain_lower'].mean()),mean_regret_upper=float(r['regret_upper'].mean())))
                for key,val in dict(selected=sel,probability=p,gain_lower=r['gain_lower'],regret_upper=r['regret_upper'],covered=covered,certificate_violation=violated).items():added[f'c{c}_bj_{key}']=val
                expenditure=np.array([expected_cost(model,q) for q in ps]);base=expenditure[0]/truth[0] if truth[0]>0 else np.inf
                prob=float(p.mean());cost=float(expenditure[sel].mean());pilot=float(raw['pilot_cost'].mean())
                saving=prob*base-cost if np.isfinite(base) else 0.;work=expenditure[0]-cost
                costs.append(dict(model=model.name,n=n,overhead=c,method='bj',pilot_cost=pilot,baseline_probability=truth[0],selected_probability=prob,baseline_deployment_cost=expenditure[0],selected_deployment_cost=cost,baseline_cost_per_expected_success=base,selected_cost_per_expected_success=cost/prob if prob else np.inf,break_even_reuses=pilot/saving if saving>1e-12 else np.inf,break_even_total_work_reuses=pilot/work if work>1e-12 else np.inf,**{f'extra_expected_completions_K{k}':k*(prob-truth[0]) for k in [1,10,100,1000,10000]},**{f'cost_per_success_K{k}':(pilot+k*cost)/(k*prob) if prob else np.inf for k in [1,10,100,1000,10000]}))
            np.savez_compressed(OUT/'trials'/f'{model.name}_n{n}_bj.npz',**added)
            print(f'Berk-Jones matched comparison: {model.name} n={n}',flush=True)
    write_csv(OUT/'benchmark_summary.csv',rows);write_csv(OUT/'pilot_costs.csv',costs)

def finite_power(config):
    rows=[];delta=config['delta']
    for b in config['finite_power']['b_values']:
        for m in config['finite_power']['attempt_counts']:
            n=int(np.ceil(b*m));k=np.arange(max(0,int(binom.ppf(1e-13,n,1/m))),min(n,int(binom.ppf(1-1e-13,n,1/m)))+1)
            weights=binom.pmf(k,n,1/m);x=k/n
            for method in ['dkw','kl','cp']:
                if method=='cp':
                    lo=np.where(k>0,beta.ppf(delta/4,np.maximum(k,1),n-k+1),0.)
                    up=np.where(k<n,beta.isf(delta/4,k+1,np.maximum(n-k,1)),1.)
                elif method=='kl':lo,up=radius_intervals(x,n,np.log(4/delta))
                else:
                    eps=np.sqrt(np.log(2/delta)/(2*n));lo=np.maximum(0,x-eps);up=np.minimum(1,x+eps)
                with np.errstate(divide='ignore'):gain=-np.expm1(m*np.log1p(-lo))-up
                power=float(weights[gain>1e-12].sum());one=gain[k==1]
                rows.append(dict(b=b,m=m,n=n,method=method,power=power,poisson_limit=1-np.exp(-b),finite_minus_limit=power-(1-np.exp(-b)),one_fast_gain=float(one[0]) if len(one) else np.nan,omitted_probability=float(1-weights.sum())))
    write_csv(OUT/'finite_power.csv',rows)

def solver(config):
    s=config['positive_solver'];out=OUT/'solver_positive';out.mkdir(exist_ok=True);exe=compile_solver()
    noise=config['screening']['confirmed_noise'];d=s['deadline'];c=8
    grid=np.arange(s['cutoff_step'],d+1,s['cutoff_step']);ps=policy_family(d,c,s['cutoff_step']);matrix=design_matrix(ps,grid)
    nlearn=sum(s['sample_sizes'])*s['replications'];learn=execute(exe,s,nlearn,0,d,s['learning_seed_start'],out/'learning.csv',noise)
    ref=execute(exe,s,s['reference_runs'],0,d,s['reference_seed_start'],out/'reference.csv',noise)
    refcdf=cdf(ref,grid);lo,up=confidence_bands(refcdf,len(ref),s['evaluation_delta'],'cp')
    val=success_probabilities(refcdf,matrix);pl=success_probabilities(lo,matrix);pu=success_probabilities(up,matrix)
    refrows=[dict(overhead=c,policy=j,cutoff=p.durations[0],probability=val[j],lower=pl[j],upper=pu[j],regret=val.max()-val[j],regret_lower=max(0,pl.max()-pu[j]),regret_upper=max(0,pu.max()-pl[j])) for j,p in enumerate(ps)]
    write_csv(out/'reference_policy_values.csv',refrows)
    decisions=[];arrays={};offset=0;frozen={0}
    for n in s['sample_sizes']:
        b=s['replications'];block=learn[offset:offset+b*n];offset+=b*n
        t=np.where(block['success'],block['cost_ticks'],np.inf).reshape(b,n)
        # Histograms avoid a b*n*G temporary.
        x=np.array([np.searchsorted(np.sort(row),grid,side='right')/n for row in t])
        pilot=block['cost_ticks'].reshape(b,n).sum(axis=1)
        empirical=success_probabilities(x,matrix)
        for method in config['methods']:
            if method=='plugin':
                selected=np.argmax(empirical>=empirical.max(axis=1)[:,None]-1e-12,axis=1);gain=np.full(b,np.nan)
            else:
                r=select(x,n,ps,grid,config['delta'],method);selected=r['selected'];gain=r['gain_lower']
            arrays[f'n{n}_{method}_selected']=selected;arrays[f'n{n}_{method}_gain_lower']=gain
            for rep,j in enumerate(selected):
                frozen.add(int(j));decisions.append(dict(n=n,overhead=c,method=method,replication=rep,selected=int(j),gain_lower=float(gain[rep]),pilot_cost=int(pilot[rep])))
        print(f'Positive case learning n={n} complete',flush=True)
    np.savez_compressed(out/'selections.npz',**arrays);write_csv(out/'decisions.csv',decisions)
    declared=[dict(policy=j,overhead=c,cutoff=ps[j].durations[0]) for j in sorted(frozen)]
    (out/'frozen_deployment_policies.json').write_text(json.dumps(declared,indent=2))
    evals={};alpha=s['evaluation_delta']/(2*len(declared));m=s['deployment_runs_per_policy']
    for i,item in enumerate(declared):
        j=item['policy'];data=execute(exe,s,m,c,item['cutoff'],s['deployment_seed_start']+i*1_000_000,out/f'deployment_p{j}.csv',noise)
        k=int(data['success'].sum());p=k/m
        evals[j]=dict(policy=j,overhead=c,cutoff=item['cutoff'],runs=m,successes=k,probability=p,lower=float(beta.ppf(alpha,k,m-k+1)) if k else 0.,upper=float(beta.isf(alpha,k+1,m-k)) if k<m else 1.,mean_cost=float(data['cost_ticks'].mean()),cost_se=float(data['cost_ticks'].std(ddof=1)/np.sqrt(m)))
        print(f'Positive case independent deployment {i+1}/{len(declared)}: cutoff {item["cutoff"]}, success {p:.4f}',flush=True)
    write_csv(out/'deployment_summary.csv',list(evals.values()));summary=[];base=evals[0]
    for n in s['sample_sizes']:
        for method in config['methods']:
            ds=[r for r in decisions if r['n']==n and r['method']==method];selected=np.array([r['selected'] for r in ds])
            weights={int(j):float(np.mean(selected==j)) for j in np.unique(selected)}
            prob=sum(w*evals[j]['probability'] for j,w in weights.items());cost=sum(w*evals[j]['mean_cost'] for j,w in weights.items())
            restart=sum(w for j,w in weights.items() if j);nonbase=[(j,w) for j,w in weights.items() if j]
            gainlo=sum(w*(evals[j]['lower']-base['upper']) for j,w in nonbase);gainup=sum(w*(evals[j]['upper']-base['lower']) for j,w in nonbase)
            if not nonbase:prob=base['probability'];cost=base['mean_cost']
            se=np.sqrt(sum(w*w*evals[j]['probability']*(1-evals[j]['probability'])/m for j,w in weights.items()))
            gainse=np.sqrt(sum(w*w*evals[j]['probability']*(1-evals[j]['probability'])/m for j,w in nonbase)+restart**2*base['probability']*(1-base['probability'])/m)
            pilot=float(np.mean([r['pilot_cost'] for r in ds]));basec=base['mean_cost']/base['probability'];saving=prob*basec-cost
            summary.append(dict(n=n,overhead=c,method=method,replications=len(ds),restart_rate=restart,heldout_probability=prob,heldout_lower=sum(w*evals[j]['lower'] for j,w in weights.items()),heldout_upper=sum(w*evals[j]['upper'] for j,w in weights.items()),heldout_conditional_se=se,baseline_probability=base['probability'],heldout_gain=prob-base['probability'],heldout_gain_lower=gainlo,heldout_gain_upper=gainup,heldout_gain_conditional_se=gainse,reference_mean_regret=sum(w*refrows[j]['regret'] for j,w in weights.items()),reference_regret_lower=sum(w*refrows[j]['regret_lower'] for j,w in weights.items()),reference_regret_upper=sum(w*refrows[j]['regret_upper'] for j,w in weights.items()),confirmed_harmful_choices=int(sum(evals[int(j)]['upper']<base['lower'] for j in selected if j)),pilot_cost=pilot,selected_deployment_cost=cost,baseline_deployment_cost=base['mean_cost'],baseline_cost_per_expected_success=basec,selected_cost_per_expected_success=cost/prob,break_even_reuses=pilot/saving if saving>1e-12 else np.inf,break_even_total_work_reuses=pilot/(base['mean_cost']-cost) if base['mean_cost']-cost>1e-12 else np.inf))
    write_csv(out/'summary.csv',summary)
    provenance=dict(noise=noise,workload_selection=config['screening']['confirmation_selection'],learning_runs=nlearn,reference_runs=len(ref),deployment_runs=m*len(declared),frozen_policy_count=len(declared),reference_baseline=float(refcdf[-1]),reference_oracle_estimate=float(val.max()),reference_best_cutoff=int(ps[int(val.argmax())].durations[0]),instance_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),config=config,intervals='Reference CDF 99% simultaneous; deployments 99% simultaneous conditional on frozen policies; joint >=98%. Gains cancel the baseline weight algebraically. Costs and break-even estimates are descriptive. Replicated training selections share deployment estimates; conditional standard errors use policy weights.')
    (out/'provenance.json').write_text(json.dumps(provenance,indent=2))

def negative(config):
    old=json.loads((ROOT/'experiments/configs/exact.json').read_text());s=old['solver'];out=RESULTS/'exact/solver'
    learn=np.genfromtxt(out/'learning.csv',delimiter=',',names=True,dtype=None,encoding='utf-8');offset=0;rows=[];decisions=[]
    for n in s['sample_sizes']:
        b=s['replications'];block=learn[offset:offset+b*n];offset+=b*n
        t=np.where(block['success'],block['cost_ticks'],np.inf).reshape(b,n);grid=np.arange(s['cutoff_step'],s['deadline']+1,s['cutoff_step'])
        x=np.array([np.searchsorted(np.sort(row),grid,side='right')/n for row in t])
        for c in s['overheads']:
            ps=policy_family(s['deadline'],c,s['cutoff_step']);r=select(x,n,ps,grid,config['delta'],'bj')
            # Baseline identity needs no additional deployment experiment.
            if np.any(r['selected']):raise RuntimeError('New negative-case deployment policies require evaluation before reporting')
            rows.append(dict(n=n,overhead=c,method='bj',replications=b,restart_rate=0.,heldout_gain=0.,reason='All selections equal baseline exactly; existing held-out baseline applies.'))
            decisions.extend(dict(n=n,overhead=c,replication=i,selected=int(j),gain_lower=float(r['gain_lower'][i])) for i,j in enumerate(r['selected']))
    write_csv(OUT/'negative_bj_summary.csv',rows);write_csv(OUT/'negative_bj_decisions.csv',decisions)
