"""The test of GD's settings: the real optimizer on a stand-in, always for the same number of simulations."""
import numpy as np
import pytest

import forward_gradient as fg
import optimize_jaxley_gd as gd
import tune_ga as tune
import tune_gd
from test_tune_ga import simulations  # noqa: F401


@pytest.fixture
def restore(monkeypatch):
    for module, names in ((fg, ('SEEDS_PER_SIDE', 'STEP_LOG10')), (gd, ('MAX_SCORES', 'WARMUP'))):
        for k in names:
            monkeypatch.setattr(module, k, getattr(module, k))
    monkeypatch.setattr(gd.Adam.__init__, '__defaults__', gd.Adam.__init__.__defaults__)


@pytest.mark.parametrize('start', ['published', 'random'])
@pytest.mark.parametrize('seeds', tune_gd.CHOICES['seeds'])
def test_every_design_costs_the_same(simulations, restore, monkeypatch, start, seeds):  # noqa: F811
    tune.start_worker(*tune.usable(*simulations))
    monkeypatch.setattr(gd, 'TARGET_LOSS', -1.0)                 # the toy network is easy: no early finish
    runs = []
    monkeypatch.setattr(tune_gd, 'Silent', lambda: runs.append(Silent()) or runs[-1])
    result = tune_gd.one_job(({**tune_gd.CURRENT, 'seeds': seeds}, 'smooth', start, 3))
    assert np.isfinite(result).all() and runs[0].checkpoint['simulations'] == tune_gd.BUDGET == 24 * 48


def test_settings_reach_the_optimizer(simulations, restore):  # noqa: F811
    tune.start_worker(*tune.usable(*simulations))
    normal = tune_gd.one_job((tune_gd.CURRENT, 'smooth', 'published', 3))
    assert normal == tune_gd.one_job((tune_gd.CURRENT, 'smooth', 'published', 3))
    for k, other in (('lr', 0.3), ('b1', 0.9), ('ADAM_B2', 0.999), ('WARMUP', ()), ('STEP_LOG10', 0.30)):
        assert tune_gd.one_job(({**tune_gd.CURRENT, k: other}, 'smooth', 'published', 3)) != normal, k
    assert all(v in tune_gd.CHOICES[k] for k, v in tune_gd.CURRENT.items())


Silent = tune_gd.Silent
