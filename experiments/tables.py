from restart_certification.paths import RESULTS
"""Generate publication tables from unchanged research summaries."""
from pathlib import Path
import argparse,csv,shutil,json,hashlib
PUB=Path(__file__).resolve().parents[1]/'paper'
def read(root,name):return list(csv.DictReader((RESULTS/name.removeprefix('results/')).open(newline='',encoding='utf-8')))
def write_table(name,caption,label,columns,header,body,small=False):
    text=r'\begin{table}[tbp]'+'\n'+r'\centering'+'\n'
    text+=r'\caption{'+caption+'}\n'+r'\label{'+label+'}\n'
    if small:text+=r'\footnotesize'+'\n'+r'\setlength{\tabcolsep}{3.5pt}'+'\n'
    else:text+=r'\small'+'\n'
    text+=r'\begin{tabular}{'+columns+'}\n'+r'\toprule'+'\n'
    text+=' & '.join(header)+r' \\'+'\n'+r'\midrule'+'\n'
    text+='\n'.join(' & '.join(row)+r' \\' for row in body)+'\n'
    text+=r'\bottomrule'+'\n'+r'\end{tabular}'+'\n'+r'\end{table}'+'\n'
    (PUB/'tables'/f'{name}.tex').write_text(text,encoding='utf-8')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--research-root',type=Path,default=PUB.parent)
    root=parser.parse_args().research_root
    (PUB/'tables').mkdir(exist_ok=True);(PUB/'figures').mkdir(exist_ok=True)
    selected_sources=['results/main/benchmark_summary.csv','results/main/finite_power.csv','results/main/pilot_costs.csv','results/main/solver_positive/summary.csv']
    bench,power,cost,solver=[read(root,n) for n in selected_sources]
    methods=['plugin','dkw','kl','cp','bj'];labels=['Empirical','DKW','KL grid','Exact grid','Berk--Jones']
    body=[]
    for m in [16,64,256,1024,4096,65536]:
        body.append([f'{m:,}']+[f"{float(next(r for r in power if float(r['b'])==4 and int(r['m'])==m and r['method']==method)['power']):.4f}" for method in methods[1:4]])
    write_table('finite_power',r'Exact binomial certification power for $n=4m$, $\delta=0.05$. The KL/exact limit is $0.981684$. Values below $0.00005$ round to $0.0000$.','tab:finite','rrrr',['Attempts $m$','DKW','KL grid','Exact grid'],body)
    models={'exponential':'Exponential','weibull_decreasing':'Weibull 0.6','weibull_increasing':'Weibull 1.6','lognormal':'Lognormal','shifted_lognormal':'Shifted lognormal','exp_mixture':'Mixture','rare_fast':'Rare fast','deterministic':'Deterministic','random_walk_search':'Random walk'}
    body=[]
    for model,label in models.items():
        rr=[next(r for r in bench if r['model']==model and r['n']=='1000' and r['overhead']=='2' and r['method']==method) for method in methods]
        body.append([label,f"{float(rr[0]['no_restart_probability']):.4f}",f"{float(rr[0]['oracle_probability']):.4f}"]+[f"{float(r['mean_probability']):.4f}" for r in rr])
    write_table('matched',r'Average selected-policy deadline success at $n=1000$, $c=2$ work ticks and $D=120$. Exact policy probabilities are averaged over 1,000 training draws per analytic population and 300 for random-walk search. The oracle is restricted to the declared policy family. Exact denotes the exact-binomial grid procedure; BJ denotes Berk--Jones.','tab:matched','lrrrrrrr',['Population','Baseline','Oracle','Empirical','DKW','KL','Exact','BJ'],body,True)
    body=[]
    for method,label in zip(methods,labels):
        r=next(r for r in solver if r['n']=='5000' and r['method']==method)
        body.append([label,f"{float(r['restart_rate']):.2f}",f"{float(r['heldout_probability']):.4f}",f"$[{float(r['heldout_gain_lower']):.4f},{float(r['heldout_gain_upper']):.4f}]$",f"{float(r['break_even_reuses']):,.0f}"])
    write_table('solver',r'Independent WalkSAT evaluation for $q=0.05$, $D=512$, $c=8$ work ticks and $n=5000$. Restart frequency is over 100 training trials. Baseline success is $0.2756$. Gain intervals follow from a 99\% simultaneous direct-deployment family, conditional on the observed training selections. The reuse crossover estimates concern work per expected completion.','tab:solver','lrrcr',['Method','Restart freq.','Success','Gain interval','Reuse crossover'],body)
    body=[]
    for model in ['lognormal','exp_mixture','rare_fast']:
        rr=[next(r for r in cost if r['model']==model and r['n']=='1000' and r['overhead']=='2' and r['method']==method) for method in ['cp','bj']]
        body.append([models[model],f"{float(rr[0]['pilot_cost'])/120:.1f}",f"{float(rr[0]['break_even_reuses']):,.0f}",f"{float(rr[1]['break_even_reuses']):,.0f}"])
    write_table('cost',r'Pilot work and estimated reuse crossovers at $n=1000$, $c=2$ and $D=120$. Pilot work is in deadline units; the two crossover columns concern work per expected completion under equation~\eqref{eq:breakeven}.','tab:cost','lrrr',['Population','Pilot work/$D$','Exact grid: repeats','BJ: repeats'],body)
    # Exact unmodified source tables accompany their presentation extracts.
    for name in selected_sources:
        dest={'benchmark_summary.csv':'matched_source.csv','finite_power.csv':'finite_power_source.csv','pilot_costs.csv':'cost_source.csv','summary.csv':'solver_source.csv'}[Path(name).name]
        shutil.copyfile(RESULTS/name.removeprefix('results/'),PUB/'tables'/dest)
    record=dict(source_sha256={n:hashlib.sha256((RESULTS/n.removeprefix('results/')).read_bytes()).hexdigest() for n in selected_sources},tables_generated_from_frozen_results=True,figures_generated_by_experiments_figures=True)
    (PUB/'NUMERICAL_CONSISTENCY.json').write_text(json.dumps(record,indent=2))
    print('Generated four publication tables from numerical summaries.')
if __name__=='__main__':main()
