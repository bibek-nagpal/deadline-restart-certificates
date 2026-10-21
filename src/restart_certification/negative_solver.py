from restart_certification.paths import RESULTS
from restart_certification.paths import INSTANCE
"""Actual WalkSAT executions with independent learning/reference/deployment seeds."""
import csv,json,subprocess,time,shutil,hashlib,os
from pathlib import Path
import numpy as np
from scipy.stats import beta
from .core import *
from .experiments import write_csv,wilson
ROOT=Path(__file__).resolve().parents[2]; OUT=RESULTS/'exact'


def compile_solver():
    compiler=os.environ.get('CXX') or shutil.which('g++')
    if not compiler:raise RuntimeError('Install a C++17 compiler and put g++ on PATH, or set CXX')
    exe=ROOT/'build'/('walksat.exe' if os.name=='nt' else 'walksat');exe.parent.mkdir(exist_ok=True)
    cmd=[compiler,'-O3','-std=c++17','-Wall','-Wextra',str(ROOT/'src/solver'/'walksat.cpp'),'-o',str(exe)]
    subprocess.run(cmd,check=True,capture_output=True,text=True)
    return exe,subprocess.check_output([compiler,'--version'],text=True).splitlines()[0]


def execute(exe,config,runs,c,cutoff,seed,path):
    path.parent.mkdir(parents=True,exist_ok=True)
    cmd=[str(exe),str(INSTANCE),str(runs),str(config['deadline']),str(c),str(cutoff),str(seed),str(path)]
    subprocess.run(cmd,check=True,capture_output=True,text=True)
    return np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf-8')


def pilot_cdf(data,grid):
    t=np.where(data['success'],data['cost_ticks'],np.inf)
    return np.mean(t[:,None]<=grid,axis=0)


def main(reanalyze=False):
    start=time.perf_counter();config=json.loads((ROOT/'experiments/configs/exact.json').read_text());s=config['solver']
    out=OUT/'solver';out.mkdir(parents=True,exist_ok=True)
    if reanalyze:
        exe=None;compiler=json.loads((out/'provenance.json').read_text())['compiler']
    else:exe,compiler=compile_solver()
    d=s['deadline'];grid=np.arange(s['cutoff_step'],d+1,s['cutoff_step'])
    def launch(runs,c,cutoff,seed,path):
        if reanalyze:return np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf-8')
        return execute(exe,s,runs,c,cutoff,seed,path)
    nlearn=sum(s['sample_sizes'])*s['replications']
    learn=launch(nlearn,0,d,1_000_000_000,out/'learning.csv')
    ref=launch(s['reference_runs'],0,d,2_000_000_000,out/'reference.csv')
    refcdf=pilot_cdf(ref,grid); lower,upper=confidence_bands(refcdf,s['reference_runs'],s['evaluation_delta'],'cp')
    rows=[]; decisions=[]; npz={}; offset=0; frozen=set(); families={}
    for c in s['overheads']:
        ps=policy_family(d,c,s['cutoff_step']);families[c]=ps;matrix=design_matrix(ps,grid)
        values=success_probabilities(refcdf,matrix);pl=success_probabilities(lower,matrix);pu=success_probabilities(upper,matrix)
        for j,p in enumerate(ps):
            rows.append(dict(overhead=c,policy=j,name=p.name,reference_probability=values[j],reference_lower=pl[j],reference_upper=pu[j],reference_regret=values.max()-values[j],reference_regret_lower=max(0,pl.max()-pu[j]),reference_regret_upper=max(0,pu.max()-pl[j])))
        frozen.add((c,0))
    for n in s['sample_sizes']:
        b=s['replications']; block=learn[offset:offset+b*n];offset+=b*n
        t=np.where(block['success'],block['cost_ticks'],np.inf).reshape(b,n)
        x=np.mean(t[:,:,None]<=grid,axis=1);pilotcost=block['cost_ticks'].reshape(b,n).sum(axis=1)
        for c,ps in families.items():
            values=success_probabilities(x,design_matrix(ps,grid))
            for method in config['methods']:
                if method=='plugin':
                    sel=np.argmax(values>=values.max(axis=1)[:,None]-1e-12,axis=1);gain=np.full(b,np.nan)
                else:
                    cert=certify(x,n,ps,grid,config['delta'],method);sel=cert['selected'];gain=cert['gain_lower']
                npz[f'n{n}_c{c}_{method}_selected']=sel;npz[f'n{n}_c{c}_{method}_gain_lower']=gain
                for rep,j in enumerate(sel):
                    frozen.add((c,int(j)))
                    decisions.append(dict(n=n,overhead=c,method=method,replication=rep,selected=int(j),gain_lower=float(gain[rep]),pilot_cost=int(pilotcost[rep])))
    np.savez_compressed(out/'selections.npz',**npz)
    write_csv(out/'reference_policy_values.csv',rows);write_csv(out/'decisions.csv',decisions)
    # Freeze all evaluation policies before collecting any deployment outcomes.
    declared=[dict(overhead=c,policy=j,cutoff=int(families[c][j].durations[0])) for c,j in sorted(frozen)]
    (out/'frozen_deployment_policies.json').write_text(json.dumps(declared,indent=2))
    evals={};evalrows=[];alpha=s['evaluation_delta']/(2*len(declared));m=s['deployment_runs_per_policy']
    for index,item in enumerate(declared):
        c,j=item['overhead'],item['policy'];p=families[c][j]
        data=launch(m,c,item['cutoff'],3_000_000_000+index*1_000_000,out/f'deployment_c{c}_p{j}.csv')
        k=int(data['success'].sum());prob=k/m
        lo=float(beta.ppf(alpha,k,m-k+1)) if k else 0.
        up=float(beta.isf(alpha,k+1,m-k)) if k<m else 1.
        entry=dict(overhead=c,policy=j,cutoff=item['cutoff'],runs=m,successes=k,probability=prob,lower=lo,upper=up,mean_cost=float(data['cost_ticks'].mean()),cost_se=float(data['cost_ticks'].std(ddof=1)/np.sqrt(m)),wall_seconds=float(data['wall_nanoseconds'].sum()/1e9))
        evalrows.append(entry);evals[c,j]=entry
        if not reanalyze:print(f'Independent solver deployment c={c} policy={j}: {prob:.4f}',flush=True)
    write_csv(out/'deployment_summary.csv',evalrows)
    summary=[]
    for n in s['sample_sizes']:
        for c in s['overheads']:
            baseline=evals[c,0];refer=[r for r in rows if r['overhead']==c]
            refmap={r['policy']:r for r in refer}
            for method in config['methods']:
                ds=[r for r in decisions if r['n']==n and r['overhead']==c and r['method']==method]
                selected=np.array([r['selected'] for r in ds]);prob=float(np.mean([evals[c,int(j)]['probability'] for j in selected]))
                cost=float(np.mean([evals[c,int(j)]['mean_cost'] for j in selected]));pilot=float(np.mean([r['pilot_cost'] for r in ds]))
                plo=float(np.mean([evals[c,int(j)]['lower'] for j in selected]));pup=float(np.mean([evals[c,int(j)]['upper'] for j in selected]))
                if np.all(selected==0):
                    # Preserve the exact identity with baseline instead of averaging
                    # 100 identical floats and inventing a tiny deployment benefit.
                    prob=baseline['probability'];cost=baseline['mean_cost']
                    plo=baseline['lower'];pup=baseline['upper']
                basec=baseline['mean_cost']/baseline['probability'];saving=prob*basec-cost
                # Repeated choices share held-out outcomes; they are not b*m independent deployments.
                weights={int(j):int((selected==j).sum())/len(selected) for j in np.unique(selected)}
                se=np.sqrt(sum(w*w*evals[c,j]['probability']*(1-evals[c,j]['probability'])/m for j,w in weights.items()))
                summary.append(dict(n=n,overhead=c,method=method,replications=len(ds),restart_rate=float((selected!=0).mean()),heldout_probability=prob,heldout_lower=plo,heldout_upper=pup,heldout_conditional_se=float(se),baseline_probability=baseline['probability'],heldout_gain=prob-baseline['probability'],heldout_gain_lower=plo-baseline['upper'] if np.any(selected) else 0.,heldout_gain_upper=pup-baseline['lower'] if np.any(selected) else 0.,reference_mean_regret=float(np.mean([refmap[int(j)]['reference_regret'] for j in selected])),reference_regret_lower=float(np.mean([refmap[int(j)]['reference_regret_lower'] for j in selected])),reference_regret_upper=float(np.mean([refmap[int(j)]['reference_regret_upper'] for j in selected])),estimated_harmful_choices=int(sum(evals[c,int(j)]['probability']<baseline['probability'] for j in selected if j)),confirmed_harmful_choices=int(sum(evals[c,int(j)]['upper']<baseline['lower'] for j in selected if j)),unresolved_restart_choices=int(sum(evals[c,int(j)]['lower']<=baseline['upper'] and evals[c,int(j)]['upper']>=baseline['lower'] for j in selected if j)),pilot_cost=pilot,selected_deployment_cost=cost,baseline_deployment_cost=baseline['mean_cost'],baseline_cost_per_expected_success=basec,selected_cost_per_expected_success=cost/prob,break_even_reuses=pilot/saving if saving>1e-12 else np.inf,**{f'cost_per_success_K{k}':(pilot+k*cost)/(k*prob) for k in config['reuse_counts']}))
    write_csv(out/'summary.csv',summary)
    manifest=dict(seconds=time.perf_counter()-start,compiler=compiler,config=config,instance_sha256=hashlib.sha256(INSTANCE.read_bytes()).hexdigest(),learning_runs=nlearn,reference_runs=len(ref),frozen_policy_count=len(declared),deployment_runs=m*len(declared),reference_baseline=float(refcdf[-1]),evaluation_notes='Reference CDF bands simultaneous at delta=.01; direct deployments separately simultaneous conditional on frozen policies at delta=.01. Probability both sets cover >=.98. Repeated training selections reuse deployment estimates; no pooled binomial CI. Cost and crossover estimates are descriptive, not confidence certificates.')
    if not reanalyze:(out/'provenance.json').write_text(json.dumps(manifest,indent=2))
