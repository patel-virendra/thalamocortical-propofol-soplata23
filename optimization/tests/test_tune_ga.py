"""The stand-ins used to choose the GA's settings, on made-up simulations with a known best point."""
import numpy as np
import pytest

import ga_engine as ga
import tune_ga as tune
from optimization_targets import SWITCH_BAND_MS

GOAL = np.full(5, 0.6)                                         # as fractions of the box
TARGET = dict(r_py_I=6.32, r_py_C=7.46, r_in_I=15.55, r_in_C=29.95, r_tc_I=3.23, r_tc_C=16.22, r_re_I=23.01, r_re_C=49.3,
              rms_slow_I=330.0, rms_slow_C=75.0, rms_fast_I=28.0, rms_fast_C=65.0)


@pytest.fixture(scope='module')
def simulations():
    """The further from GOAL, the further every rate and wave is from its target."""
    rng = np.random.default_rng(0)
    u = rng.random((800, 5))
    d = ((u - GOAL) ** 2).sum(axis=1)
    f = {k: v * np.exp(1.5 * d + rng.normal(0, 0.05, len(u))) for k, v in TARGET.items()}
    f['slow_I_slow_C'] = f['rms_slow_I'] / f['rms_slow_C']
    f['switch_s'] = rng.uniform(*np.array(SWITCH_BAND_MS) / 1000, len(u))
    f.update({k: np.zeros(len(u)) for k in tune.KEEP if k not in f})
    f['loss'] = sum(abs(f[k] / v - 1) for k, v in TARGET.items())
    f['loss'][:5] = np.nan
    return tune.LOW + tune.SPAN * u, f


@pytest.mark.parametrize('name', list(tune.STAND_INS))
def test_stand_ins_know_good_from_bad(simulations, name):
    model = tune.STAND_INS[name](*simulations, np.random.default_rng(1))
    at = lambda u: model(np.tile(tune.LOW + tune.SPAN * np.asarray(u), (400, 1)))
    good, bad = at(GOAL), at([0.05] * 5)
    assert set(tune.KEEP) <= set(good) and all(np.isfinite(v).all() for v in good.values())
    assert good['loss'].mean() < 0.4 * bad['loss'].mean()


@pytest.mark.parametrize('name', list(tune.STAND_INS))
def test_a_job_is_repeatable_and_leaves_the_budget_alone(simulations, name, monkeypatch):
    for k in ('RunFolder', 'MUTATION_SIGMA', *[k for k in tune.CHOICES if k.isupper()]):
        monkeypatch.setattr(ga, k, getattr(ga, k))
    tune.start_worker(*tune.usable(*simulations))
    settings = {**tune.CURRENT, 'pop_size': 48, 'FINAL_EXAM': True}
    a, b = tune.one_job((settings, name, 'random', 3)), tune.one_job((settings, name, 'random', 3))
    assert a == b and np.isfinite(a).all() and a != tune.one_job((settings, name, 'published', 3))
    assert all(48 % n == 0 for n in tune.CHOICES['pop_size'])
    assert all(v in tune.CHOICES[k] for k, v in tune.CURRENT.items())


def test_broad_points_fill_the_box():
    u = np.concatenate([(tune.next_points(k, None) - tune.LOW) / tune.SPAN for k in range(tune.BROAD_BATCHES)])
    assert len(np.unique(u, axis=0)) == tune.BATCH * tune.BROAD_BATCHES
    assert all(np.histogram(u[:, p], 8, (0, 1))[0].min() > 0.9 * len(u) / 8 for p in range(5))
