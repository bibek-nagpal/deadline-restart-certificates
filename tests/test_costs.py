import sys,unittest,itertools
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
import numpy as np
from restart_certification.core import fixed_cutoff
from restart_certification.models import RuntimeModel,MODELS
from restart_certification.exact_comparison import expected_cost


class ExpenditureTests(unittest.TestCase):
    def test_exhaustive_stopping_cost_with_overheads(self):
        model=RuntimeModel('test','test','two_point',(.2,1.,20.))
        policy=fixed_cutoff(7,1,2);m=len(policy.durations);answer=0.
        for outcomes in itertools.product([0,1],repeat=m):
            prob=np.prod([.2 if x==0 else .8 for x in outcomes]);cost=0.
            for j,(x,t) in enumerate(zip(outcomes,policy.durations)):
                if j:cost+=1
                runtime=1 if x==0 else 20
                cost+=min(runtime,t)
                if runtime<=t:break
            answer+=prob*cost
        self.assertAlmostEqual(answer,expected_cost(model,policy),places=12)

    def test_memoryless_cost_per_success_control(self):
        # With free restarts, exponential work / success equals its mean.
        for t in [2,18,60,120]:
            p=fixed_cutoff(120,0,t);success=1-np.exp(-120/40)
            self.assertAlmostEqual(expected_cost(MODELS[0],p)/success,40.,places=9)


if __name__=='__main__':unittest.main()
