from restart_certification.paths import RESULTS
from restart_certification.paths import INSTANCE
"""Parameterized solver and disclosed exploratory noise screen."""
import json,subprocess,shutil,time,os
from pathlib import Path
import numpy as np
from .core import policy_family,design_matrix,success_probabilities
from .experiments import write_csv
ROOT=Path(__file__).resolve().parents[2];OUT=RESULTS/'main'


def compile_solver():
    compiler=os.environ.get('CXX') or shutil.which('g++')
    if not compiler:raise RuntimeError('Install a C++17 compiler and put g++ on PATH, or set CXX')
    target=ROOT/'build'/('walksat_parameterized.exe' if os.name=='nt' else 'walksat_parameterized')
    target.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([compiler,'-O3','-std=c++17','-Wall','-Wextra',str(ROOT/'src/solver'/'walksat_parameterized.cpp'),'-o',str(target)],check=True,capture_output=True,text=True)
    return target


def execute(exe,s,runs,c,cutoff,seed,path,noise):
    path.parent.mkdir(parents=True,exist_ok=True)
    subprocess.run([str(exe),str(INSTANCE),str(runs),str(s['deadline']),str(c),str(cutoff),str(seed),str(path),str(noise[0]),str(noise[1])],check=True,capture_output=True,text=True)
    return np.genfromtxt(path,delimiter=',',names=True,dtype=None,encoding='utf-8')


def cdf(data,grid):
    t=np.where(data['success'],data['cost_ticks'],np.inf)
    return np.mean(t[:,None]<=grid,axis=0)


def screen(config):
    exe=compile_solver();s=config['positive_solver'];sc=config['screening'];c=sc['selection_overhead']
    grid=np.arange(s['cutoff_step'],s['deadline']+1,s['cutoff_step']);ps=policy_family(s['deadline'],c,s['cutoff_step'])
    matrix=design_matrix(ps,grid);rows=[]
    for i,noise in enumerate(sc['noise_rationals']):
        data=execute(exe,s,sc['runs_per_noise'],0,s['deadline'],sc['seed_start']+i*1_000_000,OUT/'screening'/f'noise_{noise[0]}_{noise[1]}.csv',noise)
        probabilities=success_probabilities(cdf(data,grid),matrix);j=int(np.argmax(probabilities))
        row=dict(noise_numerator=noise[0],noise_denominator=noise[1],runs=len(data),baseline_estimate=float(probabilities[0]),best_restart_estimate=float(probabilities[j]),estimated_gain=float(probabilities[j]-probabilities[0]),selected_cutoff=ps[j].durations[0],overhead=c,eligible=noise[0]/noise[1]<.5)
        rows.append(row);print('Exploratory screen:',row,flush=True)
    selected=max([r for r in rows if r['eligible']],key=lambda r:r['estimated_gain'])
    write_csv(OUT/'screening_summary.csv',rows)
    decision=dict(origin=sc['origin'],noise=[selected['noise_numerator'],selected['noise_denominator']],exploratory_summary=selected,independent_evaluation_required=True,all_candidates_retained=True)
    if 'confirmed_noise' in sc:
        decision['initial_noise']=decision['noise'];decision['noise']=sc['confirmed_noise']
        decision['post_screen_selection']=sc['confirmation_selection']
    (OUT/'screening_decision.json').write_text(json.dumps(decision,indent=2));return decision
