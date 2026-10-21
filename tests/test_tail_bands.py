import sys,unittest,json,inspect
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'experiments')]
import numpy as np
from scipy.stats import binom
from restart_certification.tail_bands import *
from restart_certification.core import kl_intervals,policy_family,query_grid

class TailBandTests(unittest.TestCase):
    def test_one_observation_exact_distribution(self):
        u=np.array([[.001],[.2],[.5],[.8],[.999]])
        np.testing.assert_allclose(bj_uniform_statistic(u),-np.log(np.minimum(u[:,0],1-u[:,0])),rtol=2e-15)
        # At n=1, P(S>q)=2 exp(-q), q>=log 2.
        rng=np.random.default_rng(81);s=bj_uniform_statistic(rng.uniform(size=(100000,1)))
        self.assertLess(abs(np.mean(s>np.log(40))-.05),.002)

    def test_statistic_dominates_independent_dense_grid(self):
        rng=np.random.default_rng(73);u=np.sort(rng.uniform(size=(9,7)),axis=1)
        t=np.linspace(.00001,.99999,100001)
        empirical=np.mean(u[:,:,None]<=t,axis=1)
        dense=7*bernoulli_kl(empirical,t).max(axis=1)
        exact=bj_uniform_statistic(u)
        self.assertTrue(np.all(exact>=dense-1e-10))
        self.assertLess(float(np.max(exact-dense)),.003)

    def test_rank_tolerance_probability(self):
        for m in [1000,50000]:
            r=conservative_rank(m,.049,.00025)
            self.assertLessEqual(binom.sf(r-1,m,.951),.00025)
            self.assertGreater(binom.sf(r-2,m,.951),.00025)

    def test_radius_matches_existing_kl(self):
        for n in [1,20,1000]:
            x=np.linspace(0,1,101)
            a,b=radius_intervals(x,n,np.log(120/.05));c,d=kl_intervals(x,n,.05,60)
            np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)

    def test_atom_coverage_exact_binomial(self):
        # Discrete CDF is a restriction of the uniform process; no continuity assumption.
        for n in [50,200,1000,5000]:
            k=np.arange(n+1);x=(k/n)[:,None];lo,up=bj_bands(x,n)
            for p in [.001,.02,.2,.5,.95,.999]:
                fail=(lo[:,0]>p+1e-12)|(up[:,0]<p-1e-12)
                self.assertLessEqual(float(binom.pmf(k,n,p)[fail].sum()),.049+1e-12)

    def test_calibration_rejects_silent_alpha_change(self):
        ps=policy_family(120,2,2);grid=query_grid(ps)
        with self.assertRaises(ValueError):select(np.zeros((1,len(grid))),50,ps,grid,.01,'bj')

if __name__=='__main__':unittest.main()
