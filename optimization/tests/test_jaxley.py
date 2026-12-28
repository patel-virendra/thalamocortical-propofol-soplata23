"""A real, if very small, network: 16 cells, 2 s. Forward gradients, backprop and GA must all see the same simulation.

They are compiled differently, so they round differently, and the network amplifies that within tens of milliseconds (in
float64 too). Hence: strict comparisons early in the trace, forgiving ones at the end."""
import numpy as np
import jax
import jax.numpy as jnp
import pytest

import jaxley_simulator as jx
from backprop_gradient import BackpropGradient
from forward_gradient import ForwardGradient
from optimization_targets import FREE_DEFAULTS

DURATION = 2000.0


@pytest.fixture(scope='module')
def env():
    jx.use_device(False)
    return jx.build_env(64, small=True)


@pytest.fixture(scope='module')
def noise(env):
    return jx.noise_batch(env, DURATION, range(64, 72))


@pytest.fixture(scope='module')
def forward(env, noise):
    return ForwardGradient(jx.BatchSimulator(env, DURATION), noise)(jx.to_w(FREE_DEFAULTS))


def test_noise_packing_keeps_every_event(env):
    packed = jx.poisson_noise(env, 1000.0, 64)
    events = np.concatenate([np.asarray(jx.unpack_events(env, jnp.asarray(p))) for p in packed])
    assert events.shape == (100000, 14)
    column = 0
    for k, (n, rate) in enumerate(zip(env['n_driven'], (jx.cfg.baseline_PYdr, jx.cfg.baseline_TC, jx.cfg.baseline_RE)), start=1):
        for steps in jx.pregenerate_poisson_spikes(n, rate, 1000.0, 64, seed_offset=k, dt=env['dt'], n_steps=100000):
            assert np.array_equal(np.flatnonzero(events[:, column]), np.unique(steps))
            column += 1


def test_the_seed_draws_the_resistances():
    """They used to come from the seed in config_jaxley.py, whatever the optimizer asked for."""
    def coupling(config_seed, seed):
        jx.cfg.randSeed = config_seed
        params = jx.build_env(seed, small=True)['base_params']
        return np.concatenate([np.ravel(x) for x in jax.tree_util.tree_leaves(params['axial_conductances'])])
    assert np.array_equal(coupling(69, 23), coupling(5, 23), equal_nan=True)
    assert not np.array_equal(coupling(69, 23), coupling(69, 24), equal_nan=True)


def test_parameter_map_round_trip():
    assert np.allclose(jx.to_log10(jx.to_w(FREE_DEFAULTS)), FREE_DEFAULTS, atol=1e-5)


def test_forward_gradient_is_complete(forward):
    assert forward['n_planned'] == 88 and np.isfinite(forward['loss']) and np.isfinite(forward['grad_w']).all()
    assert forward['centre']['eeg'].shape == (8, 400) and forward['details']['runs']['loss'].shape == (88,)


@pytest.fixture(scope='module')
def backprop(env, noise):
    return {balance: BackpropGradient(env, noise[:2], DURATION, balance)(jx.to_w(FREE_DEFAULTS)) for balance in (False, True)}


def test_backprop_sees_the_same_network(forward, backprop):
    for est in backprop.values():
        assert np.allclose(est['centre']['eeg'][:, :4], forward['centre']['eeg'][:2, :4], rtol=2e-3)      # the first 20 ms
        assert np.isfinite(est['grad_w']).all() and np.abs(est['grad_w']).max() > 0


def test_balanced_parts_add_up_to_the_total_gradient(backprop):
    total, parts = (backprop[b]['details']['seed_gradients'] for b in (False, True))
    assert np.allclose(parts.sum(axis=1), total[:, 0], atol=0.1 * np.abs(total).max())


@pytest.mark.parametrize('name, gate', [('PYso', 'hNa'), ('IN', 'hNa')])
def test_implicit_voltage_step_never_divides_by_zero(name, gate):
    """Until 28 December 2026 the Na activation followed v inside the implicit step, and 1 + dt * dI/dV went through zero."""
    from channels_jaxley import INChannel, PYsoChannel
    channel = {'PYso': PYsoChannel, 'IN': INChannel}[name](name=name)
    v = jnp.linspace(-90.0, 60.0, 3001)

    def current(v, before):
        states = {**{k: jnp.asarray(x) for k, x in channel.channel_states.items()}, f'{name}_{gate}': jnp.asarray(0.9)}
        states.update({k: x for k, x in channel.update_states(states, 0.01, before, channel.channel_params).items() if 'mNa' in k})
        return 1000.0 * channel.compute_current(states, v, channel.channel_params)       # mA to uA; capacitance is 1 uF/cm2

    slope = jax.vmap(lambda v: jax.grad(current)(v, jax.lax.stop_gradient(v)))(v)
    assert float((1.0 + 0.01 * slope).min()) > 0.9
