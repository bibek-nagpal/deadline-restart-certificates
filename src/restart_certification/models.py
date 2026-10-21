"""Prespecified positive runtime distributions, with analytic CDFs."""
from dataclasses import dataclass
import numpy as np
from scipy.special import ndtr


@dataclass(frozen=True)
class RuntimeModel:
    name: str
    label: str
    kind: str
    parameters: tuple

    def sample(self, rng, size):
        p = self.parameters
        if self.kind == "exponential":
            return rng.exponential(p[0], size)
        if self.kind == "weibull":
            return p[1]*rng.weibull(p[0], size)
        if self.kind == "lognormal":
            return p[2]+rng.lognormal(p[0], p[1], size)
        if self.kind == "mixture":
            first = rng.random(size) < p[0]
            return rng.exponential(np.where(first, p[1], p[2]))
        if self.kind == "two_point":
            return np.where(rng.random(size) < p[0], p[1], p[2]).astype(float)
        if self.kind == "deterministic":
            return np.full(size, float(p[0]))
        raise ValueError(self.kind)

    def cdf(self, t):
        t, p = np.asarray(t, float), self.parameters
        if self.kind == "exponential":
            return -np.expm1(-np.maximum(t, 0)/p[0])
        if self.kind == "weibull":
            return -np.expm1(-(np.maximum(t, 0)/p[1])**p[0])
        if self.kind == "lognormal":
            positive = t > p[2]
            z = np.log(np.maximum(t-p[2], 1e-300))
            return np.where(positive, ndtr((z-p[0])/p[1]), 0.)
        if self.kind == "mixture":
            return p[0]*(-np.expm1(-np.maximum(t, 0)/p[1]))+(1-p[0])*(-np.expm1(-np.maximum(t, 0)/p[2]))
        if self.kind == "two_point":
            return p[0]*(t >= p[1])+(1-p[0])*(t >= p[2])
        if self.kind == "deterministic":
            return (t >= p[0]).astype(float)
        raise ValueError(self.kind)


MODELS = [
    RuntimeModel("exponential", "Exponential (memoryless control)", "exponential", (40.,)),
    RuntimeModel("weibull_decreasing", "Weibull, shape 0.6", "weibull", (.6, 40.)),
    RuntimeModel("weibull_increasing", "Weibull, shape 1.6", "weibull", (1.6, 80.)),
    RuntimeModel("lognormal", "Lognormal, mu 3.5, sigma 1.3", "lognormal", (3.5, 1.3, 0.)),
    RuntimeModel("shifted_lognormal", "Shifted lognormal (+15)", "lognormal", (3., 1., 15.)),
    RuntimeModel("exp_mixture", "Exponential mixture (0.2 short)", "mixture", (.2, 5., 200.)),
    RuntimeModel("rare_fast", "Two-point, 2% fast", "two_point", (.02, 2., 240.)),
    RuntimeModel("deterministic", "Deterministic runtime 80", "deterministic", (80.,)),
]


class RandomWalkSearch:
    """Fresh random-walk search for target node 2 on a fixed undirected graph.

    Node zero is the reset state. The alternative branch enters a nine-node
    clique, creating slow searches. Each step chooses a neighbor uniformly.
    Runtime is the number of edge traversals to first reach node 2.
    """
    name = "random_walk_search"
    label = "Random-walk search (fixed graph)"
    kind = "graph_search"
    adjacency = [[1, 3], [0, 2], [1], [0]+list(range(4, 12))]
    adjacency += [[j for j in range(3, 12) if j != i] for i in range(4, 12)]
    deadline = 120

    def sample(self, rng, size):
        shape = (size,) if isinstance(size, int) else size
        count = int(np.prod(shape))
        states = np.zeros(count, np.int16)
        times = np.full(count, np.inf)
        active = np.arange(count)
        degrees = np.array([len(a) for a in self.adjacency])
        table = np.zeros((12, int(degrees.max())), dtype=int)
        for i, neighbors in enumerate(self.adjacency):
            table[i, :len(neighbors)] = neighbors
        for step in range(1, self.deadline+1):
            if active.size == 0:
                break
            current = states[active]
            choice = (rng.random(active.size)*degrees[current]).astype(int)
            following = table[current, choice]
            states[active] = following
            hit = following == 2
            times[active[hit]] = step
            active = active[~hit]
        return times.reshape(shape)

    def cdf(self, times):
        t = np.asarray(times)
        max_t = int(np.max(t))
        transition = np.zeros((12, 12))
        for i, neighbors in enumerate(self.adjacency):
            transition[i, neighbors] = 1/len(neighbors)
        transition[2] = 0
        transition[2, 2] = 1
        vector = np.zeros(12)
        vector[0] = 1
        values = [0.]
        for _ in range(max_t):
            vector = vector @ transition
            values.append(vector[2])
        return np.asarray(values)[np.maximum(np.floor(t).astype(int), 0)]


MODELS.append(RandomWalkSearch())
