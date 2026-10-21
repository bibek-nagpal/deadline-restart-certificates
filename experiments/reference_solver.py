from restart_certification.paths import INSTANCE
class SplitMix:
    def __init__(self,seed): self.state=seed
    def next(self):
        mask=(1<<64)-1;self.state=(self.state+0x9e3779b97f4a7c15)&mask;z=self.state
        z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask;z=((z^(z>>27))*0x94d049bb133111eb)&mask
        return z^(z>>31)
    def bounded(self,n):
        threshold=(1<<64)%n
        while True:
            r=self.next()
            if r>=threshold: return r%n


def read_cnf():
    clauses=[]
    for line in INSTANCE.read_text().splitlines():
        if not line.strip() or line[0] in 'cp%0': continue
        numbers=list(map(int,line.split()));assert numbers[-1]==0;clauses.append(numbers[:-1])
    return clauses


def reference_solve(clauses,cap,seed):
    """Slow Python implementation; recomputes break scores by testing a flip."""
    rng=SplitMix(seed);n=max(abs(lit) for cl in clauses for lit in cl)
    a=[0]+[rng.bounded(2) for _ in range(n)]
    def score(cl):return sum(a[abs(lit)]==(lit>0) for lit in cl)
    occ=[[i for i,cl in enumerate(clauses) if any(abs(l)==v for l in cl)] for v in range(n+1)]
    bad=[i for i,cl in enumerate(clauses) if not score(cl)]
    for ticks in range(1,cap+1):
        if not bad:return True,ticks
        if ticks==cap:return False,cap
        cl=clauses[bad[rng.bounded(len(bad))]];variables=list(map(abs,cl));breaks=[]
        for v in variables:
            before={i:score(clauses[i])>0 for i in occ[v]};a[v]^=1
            breaks.append(sum(before[i] and score(clauses[i])==0 for i in occ[v]));a[v]^=1
        zero=[v for v,b in zip(variables,breaks) if b==0]
        best=[v for v,b in zip(variables,breaks) if b==min(breaks)]
        if zero:v=zero[rng.bounded(len(zero))]
        elif rng.bounded(2):v=variables[rng.bounded(3)]
        else:v=best[rng.bounded(len(best))]
        before={i:score(clauses[i])>0 for i in occ[v]};a[v]^=1
        for i in occ[v]:
            after=score(clauses[i])>0
            if before[i] and not after:bad.append(i)
            elif not before[i] and after:
                at=bad.index(i);bad[at]=bad[-1];bad.pop()
    raise AssertionError('No outcome')

