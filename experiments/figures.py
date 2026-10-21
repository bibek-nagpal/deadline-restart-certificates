from restart_certification.paths import RESULTS
import os,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build/matplotlib'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
OUT=ROOT/'paper/figures'
METHODS=['plugin','dkw','kl','cp','bj']
LABELS=['Empirical','DKW','KL grid','Exact grid','Berk-Jones']
COLORS=['#777777','#d27d2d','#9966aa','#16756c','#2c65a2']
def read(p):return list(csv.DictReader((RESULTS/p.removeprefix('results/')).open()))
def save(f,name):
    f.tight_layout();f.savefig(OUT/f'{name}.png',dpi=220,bbox_inches='tight')
    f.savefig(OUT/f'{name}.pdf',bbox_inches='tight');plt.close(f)
def main():
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    rows=read('results/main/benchmark_summary.csv')
    models=list(dict.fromkeys(r['model'] for r in rows))
    short=['Exponential','Weibull 0.6','Weibull 1.6','Lognormal','Shifted lognormal','Mixture','Rare fast','Deterministic','Random walk']
    f,ax=plt.subplots(figsize=(9,4.7));x=np.arange(len(models));w=.14
    for i,(method,label,color) in enumerate(zip(METHODS,LABELS,COLORS)):
        rr=[next(r for r in rows if r['model']==model and r['n']=='1000' and r['overhead']=='2' and r['method']==method) for model in models]
        ax.bar(x+(i-2)*w,[float(r['mean_regret']) for r in rr],w,label=label,color=color)
    ax.set_xticks(x,short,rotation=30,ha='right');ax.set_ylabel('Mean regret within the fixed policy family')
    ax.legend(ncol=5,loc='lower center',bbox_to_anchor=(.5,1.02),fontsize=9);ax.set_ylim(bottom=0)
    save(f,'matched_regret')
    power=read('results/main/finite_power.csv');f,axes=plt.subplots(1,2,figsize=(9,3.5),sharey=True)
    for ax,b in zip(axes,[1,4]):
        for method,label,color in zip(METHODS[1:4],LABELS[1:4],COLORS[1:4]):
            r=[r for r in power if float(r['b'])==b and r['method']==method]
            ax.plot([int(r['m']) for r in r],[float(r['power']) for r in r],'o-',color=color,label=label,ms=4)
        ax.axhline(1-np.exp(-b),ls='--',color='black',label='KL/exact limit')
        ax.set_xscale('log',base=2);ax.set_xlabel('Attempt count m');ax.set_title('n = m' if b==1 else f'n = {b}m')
        ax.set_ylim(-.025,1.025);ax.grid(alpha=.2)
    axes[0].set_ylabel('Probability of a positive certificate');axes[1].legend(fontsize=8)
    save(f,'finite_power')
    pos=read('results/main/solver_positive/summary.csv');neg=read('results/exact/solver/summary.csv')
    f,axes=plt.subplots(1,2,figsize=(9,3.9))
    for method,label,color in zip(METHODS,LABELS,COLORS):
        rr=[r for r in pos if r['method']==method]
        axes[0].plot([int(r['n']) for r in rr],[float(r['restart_rate']) for r in rr],'o-',color=color,label=label)
        x=[int(r['n']) for r in rr];y=np.array([float(r['heldout_gain']) for r in rr])
        lo=np.array([float(r['heldout_gain_lower']) for r in rr]);hi=np.array([float(r['heldout_gain_upper']) for r in rr])
        axes[1].plot(x,y,'o-',color=color,label=label)
        if method in ['plugin','cp','bj']:axes[1].fill_between(x,lo,hi,color=color,alpha=.12)
    for ax in axes:ax.set_xscale('log');ax.set_xlabel('Pilot runs n');ax.grid(alpha=.2)
    axes[0].set_ylabel('Restart selection frequency, noise 0.05');axes[0].legend(fontsize=8)
    axes[1].set_ylabel('Held-out gain over no restart');axes[1].axhline(0,color='black',lw=.8)
    # Negative case is baseline for every certificate at all three retained n.
    axes[0].text(.04,.22,'Noise 0.5: all certificates select baseline\n(n = 50, 200, 1000)',transform=axes[0].transAxes,va='top',fontsize=8)
    save(f,'solver_confirmation')
    costs=read('results/main/pilot_costs.csv');f,axes=plt.subplots(1,2,figsize=(9,3.8))
    names=['lognormal','exp_mixture','rare_fast'];x=np.arange(3)
    for i,method in enumerate(['cp','bj']):
        rr=[next(r for r in costs if r['model']==name and r['n']=='1000' and r['overhead']=='2' and r['method']==method) for name in names]
        axes[0].bar(x+(i-.5)*.25,[float(r['pilot_cost'])/120 for r in rr],.25,label=LABELS[METHODS.index(method)],color=COLORS[METHODS.index(method)])
        axes[1].bar(x+(i-.5)*.25,[float(r['break_even_reuses']) for r in rr],.25,color=COLORS[METHODS.index(method)])
    for ax in axes:ax.set_xticks(x,['Lognormal','Mixture','Rare fast']);ax.set_yscale('log');ax.grid(axis='y',alpha=.2)
    axes[0].set_ylabel('Pilot cost / deadline');axes[1].set_ylabel('Reuses to improve cost per expected success')
    axes[0].legend();save(f,'pilot_cost')
if __name__=='__main__':main()
