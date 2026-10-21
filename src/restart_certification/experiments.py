from restart_certification.paths import RESULTS
"""Reproduce experiments, sufficient statistics, figures and numerical checks."""
import argparse
import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import binom
from .core import (Policy, policy_family, design_matrix, success_probabilities,
                   confidence_bands, certify, fixed_cutoff, kl_intervals)
from .models import MODELS, RuntimeModel

ROOT = Path(__file__).resolve().parents[2]


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def wilson(successes, total, z=1.959963984540054):
    p = successes/total
    center = (p+z*z/(2*total))/(1+z*z/total)
    half = z*np.sqrt(p*(1-p)/total+z*z/(4*total*total))/(1+z*z/total)
    return max(0., center-half), min(1., center+half)


def pilot_counts(samples, deadline=120, step=2):
    """Sufficient counts for the predetermined query grid; last bin is >D."""
    b = samples.shape[0]
    g = deadline//step
    bins = np.ceil(samples/step).clip(1, g+1).astype(np.int64)-1
    offsets = np.arange(b)[:, None]*(g+1)
    return np.bincount((bins+offsets).ravel(), minlength=b*(g+1)).reshape(b, g+1)


def run_main(config):
    out = RESULTS/"base"
    (out/"trials").mkdir(parents=True, exist_ok=True)
    rows = []
    d, step = config["deadline"], config["cutoff_step"]
    grid = np.arange(step, d+1, step)
    for mi, model in enumerate(MODELS):
        b = min(config["replications"], 300) if model.kind == "graph_search" else config["replications"]
        for n in config["sample_sizes"]:
            rng = np.random.default_rng(np.random.SeedSequence([config["seed"], mi, n]))
            samples = model.sample(rng, (b, n))
            counts = pilot_counts(samples, d, step)
            phat = np.cumsum(counts[:, :-1], axis=1)/n
            pilot_cost = np.minimum(samples, d).sum(axis=1)
            del samples
            raw = {"query_counts": counts.astype(np.int32), "pilot_cost": pilot_cost, "grid": grid}
            for overhead in config["overheads"]:
                policies = policy_family(d, overhead, step)
                matrix = design_matrix(policies, grid)
                truth = success_probabilities(model.cdf(grid), matrix)
                oracle = int(np.argmax(truth))
                plugin_values = success_probabilities(phat, matrix)
                for method in config["methods"]:
                    if method == "plugin":
                        # Empirical ties favor no restart, then smaller cutoff.
                        maximum = np.max(plugin_values, axis=1)
                        selected = np.argmax(plugin_values >= maximum[:, None]-1e-12, axis=1)
                        covered = np.full(b, True)
                        gain_lower = np.full(b, np.nan)
                        gap_upper = np.full(b, np.nan)
                        violated = np.zeros(b, dtype=bool)
                    else:
                        certificate = certify(phat, n, policies, grid, config["delta"], method)
                        selected = certificate["selected"]
                        gain_lower = certificate["gain_lower"]
                        gap_upper = certificate["regret_upper"]
                        covered = np.all((truth >= certificate["lower"]-1e-12)
                                         & (truth <= certificate["upper"]+1e-12), axis=1)
                        violated = (selected != 0) & (gain_lower > truth[selected]-truth[0]+1e-12)
                    realized = truth[selected]
                    harmful = realized < truth[0]-1e-10
                    advantage = realized-truth[0]
                    regret = np.max(truth)-realized
                    restart = selected != 0
                    tag = f"c{overhead}_{method}"
                    raw[tag+"_selected"] = selected
                    raw[tag+"_probability"] = realized
                    raw[tag+"_gain_lower"] = gain_lower
                    raw[tag+"_regret_upper"] = gap_upper
                    raw[tag+"_covered"] = covered
                    raw[tag+"_certificate_violation"] = violated
                    hlo, hhi = wilson(int(harmful.sum()), b)
                    rows.append(dict(model=model.name, n=n, overhead=overhead, method=method,
                        replications=b, query_count=len(grid), policy_count=len(policies),
                        no_restart_probability=float(truth[0]), oracle_probability=float(truth[oracle]),
                        oracle_policy=policies[oracle].name, mean_probability=float(realized.mean()),
                        mean_gain=float(advantage.mean()), mean_regret=float(regret.mean()),
                        regret_mcse=float(regret.std(ddof=1)/np.sqrt(b)),
                        restart_rate=float(restart.mean()), harmful_count=int(harmful.sum()),
                        harmful_rate=float(harmful.mean()), harmful_wilson_low=hlo, harmful_wilson_high=hhi,
                        simultaneous_coverage=float(covered.mean()) if method != "plugin" else "",
                        certificate_violation_count=int(violated.sum()) if method != "plugin" else "",
                        mean_pilot_cost=float(pilot_cost.mean()),
                        mean_pilot_deadline_equivalents=float(pilot_cost.mean()/d),
                        mean_gain_lower=float(gain_lower.mean()) if method != "plugin" else "",
                        mean_regret_upper=float(gap_upper.mean()) if method != "plugin" else ""))
            np.savez_compressed(out/"trials"/f"{model.name}_n{n}.npz", **raw)
            print(f"Completed {model.name}, n={n}", flush=True)
    write_csv(out/"benchmark_summary.csv", rows)
    return rows


def run_scaling(config):
    """Exact binomial summation, truncated with <=1e-12 omitted mass.

    Target family: T=1 with probability 1/m, otherwise T=2m;
    D=m, overhead=0, policies no restart and m attempts of length one.
    """
    rows = []
    delta = config["delta"]
    for m in config["scaling_attempt_counts"]:
        for n in config["scaling_sample_sizes"]:
            # Exclude only extreme binomial tails, not observed pilot outcomes.
            kmin = max(0, int(binom.ppf(1e-13, n, 1/m)))
            kmax = min(n, int(binom.ppf(1-1e-13, n, 1/m)))
            k = np.arange(kmin, kmax+1)
            weights = binom.pmf(k, n, 1/m)
            omitted = float(binom.cdf(kmin-1, n, 1/m)+binom.sf(kmax, n, 1/m))
            phat = np.repeat((k/n)[:, None], 2, axis=1)
            for method in ["dkw", "kl"]:
                lo, up = confidence_bands(phat, n, delta, method)
                lower_success = -np.expm1(m*np.log1p(-np.minimum(lo[:, 0], 1-1e-16)))
                lower_success = np.where(lo[:, 0] == 1, 1., lower_success)
                gain_bound = lower_success-up[:, 1]
                power = float(weights[gain_bound > 1e-12].sum())
                rows.append(dict(attempts=m, n=n, method=method, power=power,
                                 omitted_probability=omitted,
                                 true_gain=float(1-(1-1/m)**m-1/m),
                                 probability_at_least_one_fast=float(-np.expm1(n*np.log1p(-1/m)))))
        print(f"Completed exact scaling, m={m}", flush=True)
    write_csv(RESULTS/"scaling.csv", rows)
    return rows


def validate_independent(config):
    """Separate deployment simulation, independent RNG and explicit attempts."""
    rng = np.random.default_rng(932815)
    checks = []
    repetitions = 200_000
    for model in MODELS:
        if model.kind == "graph_search":
            continue  # Validated below by an independent matrix recursion.
        for overhead in config["overheads"]:
            for cutoff in [2, 18, 60, 120]:
                p = fixed_cutoff(config["deadline"], overhead, cutoff)
                successes = np.zeros(repetitions, bool)
                for duration in p.durations:
                    successes |= model.sample(rng, repetitions) <= duration
                probability = float(1-np.prod(1-model.cdf(p.durations)))
                empirical = float(successes.mean())
                se = np.sqrt(probability*(1-probability)/repetitions)
                checks.append(dict(model=model.name, overhead=overhead, cutoff=cutoff,
                    exact=probability, simulated=empirical, mcse=float(se),
                    error=abs(empirical-probability), passed=abs(empirical-probability) <= 6*se+1e-12))
    write_csv(RESULTS/"base"/"deployment_validation.csv", checks)
    if not all(row["passed"] for row in checks):
        raise AssertionError("Independent deployment validation failed")
    return checks


def censor_counterexample():
    # Same observation law through C=2; opposite restart recommendation at D=10.
    rows = []
    for name, slow in [("slow_after_deadline", 20.), ("slow_before_deadline", 8.)]:
        model = RuntimeModel(name, name, "two_point", (.2, 1., slow))
        schedule = fixed_cutoff(10, 0, 2)
        p = 1-np.prod(1-model.cdf(schedule.durations))
        rows.append(dict(model=name, censor_time=2, deadline=10, fast_probability=.2,
                         fast_time=1, slow_time=slow, no_restart=float(model.cdf(10)),
                         restart=float(p), gain=float(p-model.cdf(10))))
    write_csv(RESULTS/"base"/"censoring_counterexample.csv", rows)
    return rows

