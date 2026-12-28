"""
Random numbers shared by the NEURON, Brian2 and Jaxley versions: with the same seed, all three get the same starting values
and the same Poisson input. The key is (id1, id2, seed), as in NEURON's Random123, but the numbers come from numpy's Philox.
"""
import numpy as np


def generator(id1, id2, seed):
    return np.random.Generator(np.random.Philox(np.random.SeedSequence((int(id1), int(id2), int(seed)))))


class Randomizer:
    """Called like h.Random: normal() takes a variance."""
    def __init__(self, id1, id2, seed):
        self.rng = generator(id1, id2, seed)

    def uniform(self, low, high):
        return self.rng.uniform(low, high)

    def normal(self, mean, variance):
        return self.rng.normal(mean, variance ** 0.5)


# Second key of the Poisson input, one per population
POISSON_PY, POISSON_TC, POISSON_RE = 1, 2, 3


def poisson_times(index, population, rate_hz, duration_ms, seed, dt):
    """Event times (ms, on the time grid) of the Poisson input of one cell. index counts from 0 within the population."""
    n = int(rate_hz * duration_ms / 1000.0 * 1.5) + 100
    t = np.cumsum(generator(index, population, seed).exponential(1000.0 / rate_hz, size=n))
    return np.unique((t[t < duration_ms] / dt).astype(np.int64)) * dt
