"""The slope estimators and the descent loop, on made-up networks with known answers."""
import numpy as np
import pytest

import forward_gradient as fg
import jaxley_simulator as jx
import optimize_jaxley_gd as gd
from optimization_targets import FREE_BOUNDS, FREE_DEFAULTS
from reporting import LOSS_PARTS, RATES, STATE, WAVES, RunFolder, load_run

THETA = FREE_DEFAULTS.astype(float)


def test_design_pairs_the_seeds():
    X, seed, moved, side = fg.design(THETA, 8)
    assert len(X) == 48 and (moved < 0).sum() == 8
    for p in range(5):
        up, down = (moved == p) & (side == 1), (moved == p) & (side == -1)
        assert np.array_equal(seed[up], seed[down])
        assert np.allclose(X[up] - X[down], 2 * fg.STEP_LOG10 * np.eye(5)[p])


def test_design_respects_the_bounds():
    X = fg.design(FREE_BOUNDS[:, 1].astype(float), 8)[0]
    assert (X <= FREE_BOUNDS[:, 1] + 1e-6).all()


def test_plain_slopes_survive_a_blown_up_run():
    X, seed, moved, side = fg.design(THETA, 8)
    truth = np.array([3.0, -2.0, 0.0, 5.0, 1.0])
    loss = (X - THETA) @ truth + np.random.default_rng(0).normal(0, 0.01, 8)[seed]
    loss[20] = np.nan
    slope, _ = fg.plain_slopes(loss, X, moved, side)
    assert np.allclose(slope, truth, atol=0.05)


def test_timing_slopes_see_through_a_delayed_switch():
    """TC->PY improves the fast wave but delays the switch, and a late switch ruins the fast-wave term. In the total the two
    cancel. The timing slopes must still say: raise it."""
    X, _, moved, side = fg.design(THETA, 8)
    d, per_log10, switch_slope = X - THETA, [], []
    for draw in range(100):                                      # one draw of 48 runs says little about the slope of the switch time
        rng = np.random.default_rng(draw)
        last = fg.SWITCH_BAND_MS[1] / 1000
        switch = last - 0.5 + 10 * d[:, 3] + rng.normal(0, 2, len(X))
        late = np.maximum(switch - last, 0)
        terms = np.stack([np.full(len(X), 10.0) + rng.normal(0, .1, len(X)), 5 + rng.normal(0, .1, len(X)), 8 - 6 * d[:, 3] + 3 * late, late], axis=1)
        slope, se, timing = fg.timing_slopes(terms, switch, X, THETA)
        assert slope[2, 3] == pytest.approx(-6, abs=1e-6)
        assert timing['mean'] == pytest.approx(switch.mean(), abs=0.8)
        per_log10.append(timing['per_log10'][3])
        switch_slope.append(slope[3, 3])
    assert np.mean(per_log10) == pytest.approx(10, abs=1.5)      # standard error 0.5
    assert np.mean(switch_slope) > 0                             # and the switch term says: it is late, do not delay it further


def test_switch_slope_counts_the_stragglers():
    """Every run is outside the band by 2.5 s, half of them early and half late: the mean switch time is perfect.
    PY->IN narrows the spread, so raising it must look good even though the mean does not move."""
    X, _, moved, side = fg.design(THETA, 8)
    d = X - THETA
    sign = np.where(np.arange(len(X)) % 2, 1.0, -1.0)
    first, last = np.array(fg.SWITCH_BAND_MS) / 1000
    middle, half = (first + last) / 2, (last - first) / 2
    switch = middle + sign * (half + 2.5 - 8 * d[:, 0])
    cost = np.maximum(np.maximum(first - switch, switch - last), 0)
    slope, se, timing = fg.timing_slopes(np.stack([0 * cost, 0 * cost, 0 * cost, cost], axis=1), switch, X, THETA)
    assert timing['mean'] == pytest.approx(middle, abs=0.3) and abs(timing['per_log10'][0]) < 1
    assert slope[3, 0] == pytest.approx(-8, abs=0.5) and se[3, 0] < 1


def test_unclear_slopes_fade_out():
    slope, se = np.array([[4.0, 4.0]] * 4), np.array([[0.4, 8.0]] * 4)
    used = fg.combine_terms(slope, se)
    assert used[0] == pytest.approx(16 * 0.99) and used[1] == 0


def test_adam_matches_optax():
    optax = pytest.importorskip('optax')
    rng, adam, tx = np.random.default_rng(0), gd.Adam(0.5), optax.adam(0.1, b1=0.5, b2=0.9)
    state = tx.init(np.zeros(5, np.float32))
    for _ in range(6):
        g = rng.normal(0, 10, 5).astype(np.float32)
        update, state = tx.update(g, state)
        assert np.allclose(adam.step(g, 0.1), update, rtol=1e-4)


class ToyGradient:
    """A bowl with its bottom at x3.4 TC->PY, dressed up as 16 simulations."""

    def __init__(self, bad_step=None, lucky_step=None):
        self.goal, self.calls, self.bad_step = THETA + np.array([-0.6, 0.06, -0.3, 0.53, -0.09]), 0, bad_step
        self.lucky_step = lucky_step

    def __call__(self, w):
        self.calls += 1
        theta = np.asarray(jx.to_log10(w), float)
        loss = 5 + 30 * ((theta - self.goal) ** 2).sum() + (100 if self.calls == self.bad_step else 0) - (5 if self.calls == self.lucky_step else 0)
        u = (theta - FREE_BOUNDS[:, 0]) / (FREE_BOUNDS[:, 1] - FREE_BOUNDS[:, 0])
        centre = {k: np.full(16, 1.0) for k in LOSS_PARTS + RATES + WAVES + STATE}
        centre['loss'] = np.full(16, loss)
        return dict(loss=loss, loss_se=1.0, n_runs=16, n_planned=16, centre=centre, details={},
                    grad_w=60 * (theta - self.goal) * (FREE_BOUNDS[:, 1] - FREE_BOUNDS[:, 0]) * u * (1 - u))


def descend(folder, gradient, iterations, resume=False, rollback_se=2.0):
    run = RunFolder(str(folder), 'gd_toy', dict(seed=64), resume)
    gd.descend(run, gradient, iterations, 0.1, 0.5, rollback_se)
    return load_run(folder)['steps']


def test_descends_and_resumes_exactly(tmp_path):
    a = descend(tmp_path / 'a', ToyGradient(), 25)
    descend(tmp_path / 'b', ToyGradient(), 9)
    b = descend(tmp_path / 'b', ToyGradient(), 25, resume=True)
    assert np.array_equal([s['params'] for s in a], [s['params'] for s in b])
    assert a[-1]['summary']['best_loss'] < 7 < a[0]['loss']
    assert [round(s['lr'], 4) for s in a[:3]] == [0.025, 0.0625, 0.1]


def test_steps_back_when_really_worse(tmp_path):
    steps = descend(tmp_path / 'a', ToyGradient(bad_step=6), 9)
    best = steps[4]
    assert 'scoring that one again' in steps[5]['note'] and steps[5]['lr'] == pytest.approx(0.1)
    assert np.allclose(steps[6]['params'], best['params']) and 'really was worse' in steps[6]['note']
    assert steps[6]['lr'] == pytest.approx(0.05)                 # same step as before, half as long
    assert np.allclose(steps[6]['params_next'] - best['params'], 0.5 * (steps[5]['params'] - best['params']), rtol=0.05)
    assert not any('worse' in s['note'] for s in descend(tmp_path / 'b', ToyGradient(bad_step=6), 8, rollback_se=None))


def test_a_lucky_score_does_not_freeze_the_run(tmp_path):
    """What stopped the first seed-64 run: one score too good to be true."""
    steps = descend(tmp_path / 'a', ToyGradient(lucky_step=8), 25)
    lucky, suspect, again, after = steps[7:11]
    assert 'scoring that one again' in suspect['note'] and 'had been lucky' in again['note']
    assert np.allclose(again['params'], lucky['params']) and again['lr'] == pytest.approx(0.1)
    assert again['summary']['best_loss'] == pytest.approx((lucky['loss'] + again['loss']) / 2)
    plain = descend(tmp_path / 'b', ToyGradient(), 25)           # carries on as if nothing had happened, one iteration later
    assert np.allclose(after['params'], plain[9]['params'], atol=1e-6)


def test_resumes_in_the_middle_of_a_second_look(tmp_path):
    whole = descend(tmp_path / 'a', ToyGradient(bad_step=6), 12)
    toy = ToyGradient(bad_step=6)
    descend(tmp_path / 'b', toy, 6)
    parts = descend(tmp_path / 'b', toy, 12, resume=True)
    assert np.array_equal([s['params'] for s in whole], [s['params'] for s in parts])


def test_stage_zero_starts_from_the_best_rates_and_switch_and_is_paid_for(tmp_path):
    """Its winner has the lowest rate + switch loss, not the lowest rate loss or whole loss. The descent then starts there, and its bill includes stage 0."""
    seen = {}

    def simulator(points, noise, index):
        seen.update(points=points, index=index)
        rate = np.arange(len(points), 0, -1.0)
        rate[-1] = np.nan                                        # the best one, had it not blown up
        switch = np.zeros(len(points))
        switch[-2] = 7.0                                         # good rates, but it never leaves I
        return dict(loss_rate=rate, loss_switch=switch, switch_s=10 + switch, loss=1000 - rate, eeg=np.zeros((len(points), 2)))
    run = RunFolder(str(tmp_path / 'a'), 'gd_toy', dict(seed=64))
    start = gd.stage_zero(run, simulator, np.zeros((8, 1)), 64)
    assert np.array_equal(start, seen['points'][-3]) and len(seen['points']) == gd.STAGE0_RUNS
    assert np.bincount(seen['index']).tolist() == [12] * 8
    assert np.load(tmp_path / 'a' / 'stage0.npz')['best'] == gd.STAGE0_RUNS - 3
    gd.descend(run, ToyGradient(), 2, 0.1, 0.5, 2.0, start, gd.STAGE0_RUNS)
    steps = load_run(tmp_path / 'a')['steps']
    assert np.allclose(steps[0]['params'], start, atol=1e-5) and steps[0]['summary']['simulations'] == gd.STAGE0_RUNS + 16


def test_both_starts_cost_the_same():
    per_step = gd.DEFAULTS['forward']['seeds'] + 2 * fg.SEEDS_PER_SIDE * fg.N_FREE
    assert gd.STAGE0_RUNS % per_step == 0 and gd.STAGE0_RUNS + (gd.STEPS - gd.STAGE0_RUNS // per_step) * per_step == gd.STEPS * per_step == 32 * 48
