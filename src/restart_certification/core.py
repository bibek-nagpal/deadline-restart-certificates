"""Probability calculations and simultaneous finite-grid confidence certificates.

All inference uses a fixed sample size, an a priori query grid, and iid pilot
observations from the SAME runtime distribution as each fresh deployment run.
The confidence level is over pilot samples, not an individual deployment.
"""
from dataclasses import dataclass
import math
from functools import lru_cache
import numpy as np
from scipy.stats import beta


@dataclass(frozen=True)
class Policy:
    name: str
    durations: tuple[int, ...]
    overhead: int
    deadline: int

    def __post_init__(self):
        if (not self.durations or any(type(t) is not int or t <= 0 for t in self.durations)
                or type(self.deadline) is not int or self.deadline <= 0
                or type(self.overhead) is not int or self.overhead < 0):
            raise ValueError("Positive integer durations/deadline and integer overhead >= 0 required")
        if sum(self.durations) + (len(self.durations)-1)*self.overhead > self.deadline:
            raise ValueError("Policy exceeds deadline")


def fixed_cutoff(deadline: int, overhead: int, cutoff: int) -> Policy:
    """Restart after cutoff if time remains for overhead AND another attempt.

    The final attempt uses all remaining time, including when that is slightly
    larger than cutoff but a further restart would not leave positive run time.
    No overhead is charged before the first or after the last attempt.
    """
    if any(type(x) is not int for x in (deadline, overhead, cutoff)):
        raise ValueError("Integer tick parameters required")
    if deadline <= 0 or overhead < 0 or cutoff <= 0:
        raise ValueError("Invalid timing parameters")
    durations, remaining = [], deadline
    while remaining > cutoff + overhead:
        durations.append(cutoff)
        remaining -= cutoff + overhead
    durations.append(remaining)
    return Policy(f"cutoff_{cutoff}", tuple(durations), overhead, deadline)


def policy_family(deadline=120, overhead=0, step=2):
    if type(step) is not int or step <= 0:
        raise ValueError("step must be a positive integer")
    policies = [Policy("no_restart", (deadline,), overhead, deadline)]
    seen = {(deadline,)}
    for cutoff in range(step, deadline, step):
        p = fixed_cutoff(deadline, overhead, cutoff)
        if p.durations not in seen:
            policies.append(p)
            seen.add(p.durations)
    return policies


def query_grid(policies):
    return np.array(sorted({t for p in policies for t in p.durations}), dtype=int)


def design_matrix(policies, grid):
    """Counts each queried duration in each schedule (rows=policies)."""
    index = {int(t): j for j, t in enumerate(grid)}
    matrix = np.zeros((len(policies), len(grid)), dtype=int)
    for i, p in enumerate(policies):
        for t in p.durations:
            matrix[i, index[t]] += 1
    return matrix


def success_probabilities(cdf, matrix):
    """1-product_j(1-F(t_j)), computed without cancellation near zero.

    cdf may have batch dimensions. Dot products avoid 0*(-inf) by explicitly
    treating entries equal to one, without perturbing their exact probability.
    """
    cdf = np.asarray(cdf, dtype=float)
    matrix = np.asarray(matrix)
    if np.any((cdf < 0) | (cdf > 1)) or not np.all(np.isfinite(cdf)):
        raise ValueError("CDF values must be finite and in [0,1]")
    with np.errstate(divide="ignore"):
        logs = np.log1p(-np.where(cdf == 1, 0, cdf))
    out = -np.expm1(logs @ matrix.T)
    certain = (cdf == 1).astype(int) @ (matrix.T > 0)
    return np.where(certain > 0, 1.0, out)


def empirical_cdf(samples, grid):
    """One-dimensional pilot; +inf denotes administratively censored runs.

    Inf must mean a runtime strictly beyond max(grid), NOT an unknown runtime
    stopped before that point. Early censoring needs the separate bounds below.
    """
    samples = np.asarray(samples, dtype=float)
    if samples.ndim != 1 or samples.size == 0 or np.any(np.isnan(samples)) or np.any(samples <= 0):
        raise ValueError("A nonempty vector of positive runtimes is required")
    return np.searchsorted(np.sort(samples), grid, side="right") / samples.size


def bernoulli_kl(x, p):
    """Binary relative entropy, including endpoint limits."""
    x, p = np.broadcast_arrays(np.asarray(x, float), np.asarray(p, float))
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(x == 0, 0.0, x*np.log(x/p))
        b = np.where(x == 1, 0.0, (1-x)*np.log((1-x)/(1-p)))
    return a+b


def kl_intervals(phat, n, delta=.05, query_count=None):
    """Chernoff inversion with a union bound over predetermined query times.

    Each of the 2G one-sided binomial tails receives delta/(2G). These are
    conservative Chernoff intervals, not exact Clopper-Pearson intervals.
    """
    phat = np.asarray(phat, float)
    g = phat.shape[-1] if query_count is None else query_count
    if n <= 0 or not 0 < delta < 1 or g < 1 or np.any((phat < 0) | (phat > 1)):
        raise ValueError("Invalid confidence parameters")
    radius = math.log(2*g/delta)/n
    lo, hi = np.zeros_like(phat), phat.copy()
    for _ in range(52):
        mid = (lo+hi)/2
        outside = bernoulli_kl(phat, mid) > radius
        lo = np.where(outside, mid, lo)
        hi = np.where(outside, hi, mid)
    # Taking the outward endpoint preserves conservative rounding.
    lower = lo
    lo, hi = phat.copy(), np.ones_like(phat)
    for _ in range(52):
        mid = (lo+hi)/2
        outside = bernoulli_kl(phat, mid) > radius
        hi = np.where(outside, mid, hi)
        lo = np.where(outside, lo, mid)
    upper = hi
    return lower, upper


@lru_cache(maxsize=32)
def _cp_table(n, delta, g):
    """Two one-sided exact binomial inversions, each of size delta/(2G)."""
    alpha=delta/(2*g)
    k=np.arange(n+1)
    lower=np.zeros(n+1)
    upper=np.ones(n+1)
    lower[1:]=beta.ppf(alpha,k[1:],n-k[1:]+1)
    upper[:-1]=beta.isf(alpha,k[:-1]+1,n-k[:-1])
    return lower,upper


def cp_intervals(phat,n,delta=.05,query_count=None):
    """Bonferroni-adjusted Clopper-Pearson; phat must be binomial counts/n.

    'Exact' denotes binomial-tail inversion with conservative finite-sample
    coverage; beta quantiles are evaluated in ordinary floating-point arithmetic.
    """
    phat=np.asarray(phat,float)
    g=phat.shape[-1] if query_count is None else query_count
    if type(n) is not int or n<=0 or not 0<delta<1 or g<1 or np.any(~np.isfinite(phat)):
        raise ValueError("Invalid binomial confidence parameters")
    k=np.rint(n*phat).astype(int)
    if np.any((k<0)|(k>n)) or np.any(np.abs(n*phat-k)>1e-7):
        raise ValueError("Exact binomial intervals require observed counts/n")
    lower,upper=_cp_table(n,delta,int(g))
    return lower[k],upper[k]


def confidence_bands(phat, n, delta=.05, method="dkw"):
    phat = np.asarray(phat, float)
    if n <= 0 or not 0 < delta < 1:
        raise ValueError("Invalid confidence parameters")
    if method == "dkw":
        eps = math.sqrt(math.log(2/delta)/(2*n))
        lower, upper = np.maximum(0, phat-eps), np.minimum(1, phat+eps)
    elif method == "kl":
        lower, upper = kl_intervals(phat, n, delta)
    elif method == "cp":
        lower, upper = cp_intervals(phat,n,delta)
    else:
        raise ValueError("method must be dkw, kl or cp")
    # CDF monotonicity: past lower bounds and future upper bounds are valid.
    lower = np.maximum.accumulate(lower, axis=-1)
    upper = np.minimum.accumulate(upper[..., ::-1], axis=-1)[..., ::-1]
    return lower, upper


def certify(phat, n, policies, grid, delta=.05, method="dkw", margin=0.):
    """Select the largest lower bound and restart only with certified gain.

    Policy zero MUST be no restart, observed at the full deployment deadline.
    No-restart's gain over itself is set to exactly zero. An upper bound on
    regret relative to the finite policy family is also returned. It is not
    a bound against every continuous-time or adaptive restart strategy.
    """
    if policies[0].durations != (policies[0].deadline,):
        raise ValueError("Policy zero must be no restart")
    matrix = design_matrix(policies, grid)
    lower, upper = confidence_bands(phat, n, delta, method)
    pl, pu = success_probabilities(lower, matrix), success_probabilities(upper, matrix)
    gains = pl-pu[..., [0]]
    gains[..., 0] = 0.
    # Favor no restart in numerical ties, and require a strictly positive gain.
    candidate = np.argmax(gains, axis=-1)
    best_gain = np.take_along_axis(gains, np.asarray(candidate)[..., None], axis=-1)[..., 0]
    selected = np.where(best_gain > margin + 1e-12, candidate, 0)
    selected_lower = np.take_along_axis(pl, np.asarray(selected)[..., None], axis=-1)[..., 0]
    regret_upper = np.maximum(0, np.max(pu, axis=-1)-selected_lower)
    return dict(selected=selected, gain_lower=best_gain, lower=pl, upper=pu,
                regret_upper=regret_upper, cdf_lower=lower, cdf_upper=upper)


def early_censor_bounds(cdf_at_observed_grid, grid, censor_time):
    """Population identification bounds, not finite-sample confidence bands.

    Above a common censor time C, F(t) can be anything from F(C) to 1.
    This intentionally does not substitute a Kaplan-Meier plateau as truth.
    """
    known = np.asarray(grid) <= censor_time
    if not np.any(np.asarray(grid) == censor_time):
        raise ValueError("Censor time must occur on the grid")
    f = np.asarray(cdf_at_observed_grid, float)
    fc = f[..., np.flatnonzero(np.asarray(grid) == censor_time)[0]]
    lower = np.where(known, f, fc[..., None])
    upper = np.where(known, f, 1.)
    return lower, upper

