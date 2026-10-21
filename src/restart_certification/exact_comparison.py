from restart_certification.paths import RESULTS
"""Exact-binomial comparison on the same fixed pilot observations."""
import csv
import json
from pathlib import Path
import numpy as np
from scipy.stats import binom
from scipy.integrate import quad
from .core import *
from .models import MODELS
from .experiments import write_csv, wilson
ROOT=Path(__file__).resolve().parents[2]
OUT=RESULTS/'exact'


def expected_cost(model,policy):
    """E consumed runtime including overhead only when the next attempt starts."""
    def capped(t):
        if model.kind=='graph_search': return float(np.sum(1-model.cdf(np.arange(t))))
        if model.kind=='two_point':
            p,a,b=model.parameters; return p*min(a,t)+(1-p)*min(b,t)
        if model.kind=='deterministic': return min(model.parameters[0],t)
        points=[model.parameters[2]] if model.kind=='lognormal' and 0<model.parameters[2]<t else None
        return quad(lambda u: float(1-model.cdf(u)),0,t,points=points,epsabs=1e-9)[0]
    reach=1.; value=0.
    for j,t in enumerate(policy.durations):
        value+=reach*(capped(t)+(policy.overhead if j else 0))
        reach*=1-float(model.cdf(t))
    return value


def matched_comparison():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'trials').mkdir(exist_ok=True)
    config=json.loads((ROOT/'experiments/configs/base.json').read_text())
    original=list(csv.DictReader((RESULTS/'base/benchmark_summary.csv').open()))
    rows=[dict(r) for r in original]; costs=[]; nesting=[]
    for model in MODELS:
        for n in config['sample_sizes']:
            raw=np.load(RESULTS/'base/trials'/f'{model.name}_n{n}.npz')
            grid=raw['grid']; x=np.cumsum(raw['query_counts'][:,:-1],axis=1)/n
            b=len(x); added={}
            for c in config['overheads']:
                ps=policy_family(config['deadline'],c,config['cutoff_step']); matrix=design_matrix(ps,grid)
                truth=success_probabilities(model.cdf(grid),matrix); oracle=int(np.argmax(truth))
                r=certify(x,n,ps,grid,config['delta'],'cp'); selected=r['selected']
                kl_gain=raw[f'c{c}_kl_gain_lower']; kl_sel=raw[f'c{c}_kl_selected']
                assert np.all(r['gain_lower']>=kl_gain-2e-14)
                assert np.all((kl_sel==0)|(selected!=0))
                nesting.append(dict(model=model.name,n=n,overhead=c,min_gain_difference=float(np.min(r['gain_lower']-kl_gain)),kl_certifications=int((kl_sel!=0).sum()),cp_certifications=int((selected!=0).sum())))
                realized=truth[selected]; regret=truth.max()-realized; harm=realized<truth[0]-1e-10
                covered=np.all((truth>=r['lower']-1e-12)&(truth<=r['upper']+1e-12),axis=1)
                violated=(selected!=0)&(r['gain_lower']>realized-truth[0]+1e-12)
                hlo,hhi=wilson(int(harm.sum()),b)
                rows.append(dict(model=model.name,n=n,overhead=c,method='cp',replications=b,query_count=len(grid),policy_count=len(ps),no_restart_probability=float(truth[0]),oracle_probability=float(truth[oracle]),oracle_policy=ps[oracle].name,mean_probability=float(realized.mean()),mean_gain=float((realized-truth[0]).mean()),mean_regret=float(regret.mean()),regret_mcse=float(regret.std(ddof=1)/np.sqrt(b)),restart_rate=float((selected!=0).mean()),harmful_count=int(harm.sum()),harmful_rate=float(harm.mean()),harmful_wilson_low=hlo,harmful_wilson_high=hhi,simultaneous_coverage=float(covered.mean()),certificate_violation_count=int(violated.sum()),mean_pilot_cost=float(raw['pilot_cost'].mean()),mean_pilot_deadline_equivalents=float(raw['pilot_cost'].mean()/config['deadline']),mean_gain_lower=float(r['gain_lower'].mean()),mean_regret_upper=float(r['regret_upper'].mean())))
                for key,val in dict(selected=selected,probability=realized,gain_lower=r['gain_lower'],regret_upper=r['regret_upper'],covered=covered,certificate_violation=violated).items(): added[f'c{c}_cp_{key}']=val
                expenditure=np.array([expected_cost(model,p) for p in ps]); base=expenditure[0]/truth[0] if truth[0]>0 else np.inf
                for method in ['plugin','dkw','kl','cp']:
                    sel=selected if method=='cp' else raw[f'c{c}_{method}_selected']
                    # Averaging across independent training draws defines a randomized learned-policy procedure.
                    p=float(truth[sel].mean()); cost=float(expenditure[sel].mean()); pilot=float(raw['pilot_cost'].mean())
                    saving=p*base-cost if p>0 and np.isfinite(base) else 0.
                    work_saving=expenditure[0]-cost
                    costs.append(dict(model=model.name,n=n,overhead=c,method=method,pilot_cost=pilot,baseline_probability=truth[0],selected_probability=p,baseline_deployment_cost=expenditure[0],selected_deployment_cost=cost,baseline_cost_per_expected_success=base,selected_cost_per_expected_success=cost/p if p else np.inf,break_even_reuses=pilot/saving if saving>1e-12 else np.inf,break_even_total_work_reuses=pilot/work_saving if work_saving>1e-12 else np.inf,**{f'extra_expected_completions_K{k}':k*(p-truth[0]) for k in [1,10,100,1000,10000]},**{f'cost_per_success_K{k}':(pilot+k*cost)/(k*p) if p else np.inf for k in [1,10,100,1000,10000]}))
            np.savez_compressed(OUT/'trials'/f'{model.name}_n{n}_cp.npz',**added)
            print(f'Matched CP and cost: {model.name} n={n}',flush=True)
    write_csv(OUT/'benchmark_summary.csv',rows)
    write_csv(OUT/'pilot_costs.csv',costs); write_csv(OUT/'cp_nesting.csv',nesting)

