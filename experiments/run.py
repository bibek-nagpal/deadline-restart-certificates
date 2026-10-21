"""One portable entry point; run from the repository root."""
from pathlib import Path
import os,sys,argparse,time,json,hashlib,csv,subprocess,unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
os.environ.setdefault('MPLCONFIGDIR',str(ROOT/'build/matplotlib'))

def canonical(path):
    h=hashlib.sha256()
    with path.open(newline='',encoding='utf-8') as handle:
        reader=csv.DictReader(handle);names=[n for n in reader.fieldnames if n not in ['wall_nanoseconds','wall_seconds']]
        for row in reader:h.update((json.dumps([row[n] for n in names],separators=(',',':'))+'\n').encode())
    return h.hexdigest()

def compare_results(destination):
    import numpy as np
    hashes={};arrays=0
    for path in sorted((ROOT/'results').rglob('*.csv')):
        rel=path.relative_to(ROOT/'results');other=destination/rel
        if not other.is_file():raise AssertionError(f'Missing reproduced CSV: {rel}')
        expected=canonical(path);actual=canonical(other)
        if expected!=actual:raise AssertionError(f'Numerical CSV mismatch: {rel}')
        hashes[rel.as_posix()]=actual
    for path in sorted((ROOT/'results').rglob('*.npz')):
        rel=path.relative_to(ROOT/'results');other=destination/rel
        with np.load(path) as a,np.load(other) as b:
            if set(a.files)!=set(b.files):raise AssertionError(str(rel))
            for key in a.files:np.testing.assert_array_equal(a[key],b[key]);arrays+=1
    a=json.loads((ROOT/'results/main/bj_calibration.json').read_text())
    b=json.loads((destination/'main/bj_calibration.json').read_text())
    if a!=b:raise AssertionError('Calibration metadata mismatch')
    return dict(csv_files_identical=len(hashes),npz_arrays_identical=arrays,calibration_metadata_identical=True,excluded_columns=['wall_nanoseconds','wall_seconds'],csv_sha256=hashes)

def tests():
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.discover(str(ROOT/'tests')))
    if not result.wasSuccessful():raise SystemExit(1)
    return dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors))

def smoke():
    import numpy as np
    from restart_certification.core import policy_family,query_grid,design_matrix,success_probabilities
    from restart_certification.tail_bands import select
    from restart_certification.models import MODELS
    policies=policy_family(120,2,2);grid=query_grid(policies)
    rng=np.random.default_rng(1841);sample=MODELS[5].sample(rng,(12,50))
    empirical=np.mean(sample[:,:,None]<=grid,axis=1)
    truth=success_probabilities(MODELS[5].cdf(grid),design_matrix(policies,grid))
    for method in ['dkw','kl','cp','bj']:
        result=select(empirical,50,policies,grid,method=method)
        assert result['selected'].shape==(12,)
        assert np.all(result['gain_lower']>=0)
        assert np.all(np.isfinite(truth[result['selected']]))
    print('Smoke test passed: all four certificates, fixed schedules, and analytic probabilities')
    return dict(methods_checked=4,pilot_replications=12)

def verify():
    from fetch_data import check_instance
    check_instance()
    from verify import main
    return main()

def reproduce(destination):
    if destination.exists() and any(destination.iterdir()):raise FileExistsError('Use a fresh --output directory to preserve prior runs')
    destination.mkdir(parents=True,exist_ok=True)
    os.environ['DRC_OUTPUT_ROOT']=str(destination)
    from fetch_data import check_instance
    check_instance()
    # Imports must follow output-root selection.
    from restart_certification.experiments import run_main,validate_independent,censor_counterexample
    import restart_certification.experiments as analytic
    from restart_certification.exact_comparison import matched_comparison
    from restart_certification.tail_bands import calibrate
    from restart_certification.solver import screen
    from restart_certification.negative_solver import main as negative_solver
    from pipeline import comparison,finite_power,solver,negative
    base=json.loads((ROOT/'experiments/configs/base.json').read_text())
    config=json.loads((ROOT/'experiments/configs/main.json').read_text())
    stage_times={}
    def stage(name,fn):
        start=time.perf_counter();fn();stage_times[name]=round(time.perf_counter()-start,3)
        print(f'{name}: {stage_times[name]:.3f} seconds',flush=True)
    stage('fresh_matched_pilots',lambda:run_main(base))
    # These independent analytic checks write into the base stage.
    stage('analytic_deployment_validation',lambda:validate_independent(base))
    censor_counterexample()
    stage('exact_grid_and_costs',matched_comparison)
    stage('global_band_calibration',lambda:calibrate(config,destination/'main'))
    stage('exploratory_noise_screen',lambda:screen(config))
    stage('negative_solver',negative_solver)
    stage('global_matched_comparison',lambda:comparison(config))
    stage('finite_power',lambda:finite_power(config))
    stage('positive_solver',lambda:solver(config))
    stage('negative_global_band',lambda:negative(config))
    record=compare_results(destination);record['stage_seconds']=stage_times
    record['actual_solver_runs']=1820000
    (destination/'REPRODUCTION.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f"Full reproduction passed: {record['csv_files_identical']} CSV files; {record['npz_arrays_identical']} NPZ arrays",flush=True)
    return record

def assets():
    from figures import main as figures
    from tables import main as tables
    figures()
    # Table builder has its own optional parser; isolate it from this command.
    old=sys.argv;sys.argv=[old[0]]
    try:tables()
    finally:sys.argv=old
    return dict(figures=4,tables=4)

def build_paper():
    import shutil
    tectonic=os.environ.get('TECTONIC') or shutil.which('tectonic')
    if tectonic:
        command=[tectonic,'--keep-logs','main.tex']
        subprocess.run(command,cwd=ROOT/'paper',check=True)
    else:
        if not shutil.which('pdflatex') or not shutil.which('bibtex'):raise RuntimeError('Install Tectonic or a TeX distribution with pdflatex and bibtex')
        for command in [['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],['bibtex','main'],['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex'],['pdflatex','-interaction=nonstopmode','-halt-on-error','main.tex']]:
            subprocess.run(command,cwd=ROOT/'paper',check=True)
    print('Built paper/main.pdf')
    return dict(pdf='paper/main.pdf')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['smoke','test','fetch-data','verify','reproduce','assets','paper','check-paper','manifest','check-manifest'])
    parser.add_argument('--output',type=Path,default=ROOT/'build/reproduction')
    args=parser.parse_args();start=time.perf_counter();(ROOT/'build').mkdir(exist_ok=True)
    if args.command=='smoke':result=smoke()
    elif args.command=='test':result=tests()
    elif args.command=='fetch-data':
        from fetch_data import main as fetch
        fetch();result={'checksum_verified':True}
    elif args.command=='verify':result=verify()
    elif args.command=='reproduce':result=reproduce(args.output.resolve())
    elif args.command=='assets':result=assets()
    elif args.command=='paper':result=build_paper()
    elif args.command=='check-paper':
        from check_paper import main as check_paper
        result=check_paper()
    else:
        from release_manifest import main as manifest
        result=manifest(args.command=='manifest')
    seconds=round(time.perf_counter()-start,3)
    record=dict(command=args.command,seconds=seconds,result=result)
    (ROOT/'build'/f'{args.command}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(f'{args.command}: {seconds:.3f} seconds',flush=True)
if __name__=='__main__':main()
