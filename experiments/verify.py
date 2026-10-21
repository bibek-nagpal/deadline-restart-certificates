"""Independent trajectories, seed accounting, policy and calibration checks."""
from pathlib import Path
import sys,json,csv,inspect,hashlib,math
import numpy as np
from scipy.stats import binom
from restart_certification.paths import ROOT,RESULTS
from restart_certification.tail_bands import select
from restart_certification.core import policy_family,design_matrix,success_probabilities
from restart_certification.solver import compile_solver,execute
from reference_solver import SplitMix,read_cnf,reference_solve
OUT=RESULTS/'main'
def read(p):return list(csv.DictReader(p.open()))
def main():
    checks={}
    # Generalize the slow independent reference, which recomputes every break score.
    source=inspect.getsource(reference_solve).replace('def reference_solve(clauses,cap,seed):','def reference_noise(clauses,cap,seed,noise):').replace('elif rng.bounded(2):','elif rng.bounded(noise[1])>=noise[1]-noise[0]:')
    ns={'SplitMix':SplitMix};exec(source,ns);reference=ns['reference_noise'];clauses=read_cnf()
    learn=np.genfromtxt(OUT/'solver_positive/learning.csv',delimiter=',',names=True,dtype=None,encoding='utf-8')
    for i in np.linspace(0,len(learn)-1,50,dtype=int):
        row=learn[i];ok,ticks=reference(clauses,512,int(row['seed'])*128,(1,20))
        assert ok==bool(row['success']) and ticks==row['cost_ticks']
    checks['independent_noise_005_trajectories']=50
    # Confirm rational 1/2 exactly retains the original solver trajectories.
    config=json.loads((ROOT/'experiments/configs/main.json').read_text());s=config['positive_solver'];exe=compile_solver()
    replay=execute(exe,s,1000,0,512,1_000_000_000,ROOT/'build/noise_half_replay.csv',[1,2])
    original=np.genfromtxt(RESULTS/'exact/solver/learning.csv',max_rows=1000,delimiter=',',names=True,dtype=None,encoding='utf-8')
    for field in ['seed','success','cost_ticks','attempts','last_attempt_ticks']:np.testing.assert_array_equal(replay[field],original[field])
    checks['original_noise_half_replayed_runs']=1000
    # Independently replay residual budget and multiple fresh attempts for 20 deployments.
    declared=json.loads((OUT/'solver_positive/frozen_deployment_policies.json').read_text())
    done=0
    for item in declared[1:6]:
        data=np.genfromtxt(OUT/f'solver_positive/deployment_p{item["policy"]}.csv',max_rows=4,delimiter=',',names=True,dtype=None,encoding='utf-8')
        for row in data:
            remaining=512;cost=0;attempts=0;solved=False
            while remaining>0:
                cutoff=item['cutoff'];cap=cutoff if remaining>cutoff+8 else remaining
                solved,ticks=reference(clauses,cap,int(row['seed'])*128+attempts,(1,20));attempts+=1
                cost+=ticks;remaining-=ticks
                if solved or not remaining:break
                cost+=8;remaining-=8
            assert solved==bool(row['success']) and cost==row['cost_ticks'] and attempts==row['attempts'];done+=1
    checks['independent_multi_attempt_deployments']=done
    # Non-overlapping run-seed streams, and run-budget constraints, across all cases.
    seeds=set();total=0
    files=[*sorted((RESULTS/'exact/solver').glob('deployment_c*.csv')),RESULTS/'exact/solver/learning.csv',RESULTS/'exact/solver/reference.csv',*sorted((OUT/'screening').glob('*.csv')),*sorted((OUT/'solver_positive').glob('deployment_p*.csv')),OUT/'solver_positive/learning.csv',OUT/'solver_positive/reference.csv']
    for path in files:
        local=set()
        with path.open() as f:
            for r in csv.DictReader(f):
                seed=int(r['seed']);assert seed not in seeds and seed not in local;local.add(seed)
                assert 1<=int(r['cost_ticks'])<=512
                if r['success']=='0':assert r['cost_ticks']=='512'
                assert int(r['attempts'])<128
        seeds.update(local);total+=len(local)
    checks['disjoint_actual_runs_old_screen_confirmation']=total
    grid=np.arange(8,513,8);ps=policy_family(512,8,8);matrix=design_matrix(ps,grid);offset=0
    selections=np.load(OUT/'solver_positive/selections.npz')
    for n in s['sample_sizes']:
        block=learn[offset:offset+100*n];offset+=100*n
        t=np.where(block['success'],block['cost_ticks'],np.inf).reshape(100,n)
        x=np.array([np.searchsorted(np.sort(row),grid,side='right')/n for row in t])
        for method in ['dkw','kl','cp','bj']:
            result=select(x,n,ps,grid,method=method)
            np.testing.assert_array_equal(result['selected'],selections[f'n{n}_{method}_selected'])
        assert np.all((selections[f'n{n}_kl_selected']==0)|(selections[f'n{n}_cp_selected']!=0))
    checks['positive_certified_decisions_reconstructed']=1600
    rv={int(r['policy']):r for r in read(OUT/'solver_positive/reference_policy_values.csv')}
    ev={int(r['policy']):r for r in read(OUT/'solver_positive/deployment_summary.csv')}
    for j,e in ev.items():
        assert float(e['upper'])>=float(rv[j]['lower']) and float(e['lower'])<=float(rv[j]['upper'])
    checks['positive_reference_direct_interval_overlap']=len(ev)
    for r in read(OUT/'solver_positive/summary.csv'):
        assert float(r['heldout_gain_lower'])<=float(r['heldout_gain'])<=float(r['heldout_gain_upper'])
        if float(r['restart_rate'])==0:assert float(r['heldout_gain'])==0 and float(r['break_even_reuses'])==float('inf')
    checks['gain_intervals_and_baseline_cost_identities']=True
    cal=json.loads((OUT/'bj_calibration.json').read_text())
    for r in cal['thresholds']:
        assert binom.sf(r['rank']-1,r['calibration_replications'],1-r['conditional_tail_target'])<=r['per_n_calibration_error']
    checks['finite_calibration_tolerance_bounds']=True
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2));print(json.dumps(checks,indent=2))
    return checks
