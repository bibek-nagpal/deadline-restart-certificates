import sys
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src')]
import numpy as np
from scipy.stats import binom, binomtest
from restart_certification.core import *


class ExactBinomialTests(unittest.TestCase):
    def test_matches_independent_scipy_api(self):
        for n in [1,7,100]:
            x=np.arange(n+1)/n
            lo,up=cp_intervals(x,n,.05,3)
            for k in range(n+1):
                ref=binomtest(k,n).proportion_ci(confidence_level=1-.05/3,method='exact')
                self.assertAlmostEqual(lo[k],ref.low,places=11)
                self.assertAlmostEqual(up[k],ref.high,places=11)

    def test_binomial_coverage_and_nesting(self):
        for n in [5,20,100,1000]:
            x=(np.arange(n+1)/n)[:,None]
            for g in [1,2,60]:
                lo,up=cp_intervals(x,n,.05,g)
                kl,ku=kl_intervals(x,n,.05,g)
                self.assertTrue(np.all(lo>=kl-2e-14))
                self.assertTrue(np.all(up<=ku+2e-14))
                for p in [.001,.02,.2,.5,.95,.999]:
                    bad=(p<lo[:,0]-1e-13)|(p>up[:,0]+1e-13)
                    self.assertLessEqual(binom.pmf(np.arange(n+1),n,p)[bad].sum(),.05/g+1e-12)

    def test_postselection_multinomial(self):
        ps=[Policy('baseline',(4,),0,4),Policy('twice',(2,2),0,4)]
        n=12; rows=[]; weights=[]
        for a in range(n+1):
            for b in range(n-a+1):
                c=n-a-b
                rows.append([a/n,(a+b)/n])
                weights.append(math.factorial(n)/math.prod(math.factorial(v) for v in [a,b,c])*.3**a*.2**b*.5**c)
        r=certify(np.array(rows),n,ps,[2,4],method='cp')
        bad=(r['selected']!=0)&(r['gain_lower']>.01+1e-12)
        self.assertLessEqual(np.array(weights)[bad].sum(),.05+1e-12)

    def test_pointwise_certification_dominance(self):
        rng=np.random.default_rng(818)
        ps=policy_family(120,2,2); grid=np.arange(2,121,2)
        counts=rng.multinomial(200,np.repeat(1/61,61),size=300)
        x=np.cumsum(counts[:,:-1],axis=1)/200
        cp=certify(x,200,ps,grid,method='cp'); kl=certify(x,200,ps,grid,method='kl')
        self.assertTrue(np.all(cp['gain_lower']>=kl['gain_lower']-2e-14))
        self.assertTrue(np.all((kl['selected']==0)|(cp['selected']!=0)))

    def test_observed_count_requirement(self):
        with self.assertRaises(ValueError): cp_intervals([.123],10)
        with self.assertRaises(ValueError): cp_intervals([float('nan')],10)


if __name__=='__main__': unittest.main()
