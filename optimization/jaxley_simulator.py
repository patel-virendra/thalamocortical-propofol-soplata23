"""
The Jaxley network, wrapped for optimizers.

One network, one step function and one noise generator for the GA and for both GD methods. Give them the same conductances
and the same seed and they simulate the same brain.
"""
import contextlib
import gc
import io
import math
import os
import sys

os.environ.setdefault('XLA_PYTHON_CLIENT_PREALLOCATE', 'false')       # 6 GB of VRAM: ask politely, not all at once
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'Jaxley-implementation'))

import numpy as np
import jax
import jax.numpy as jnp

_argv, sys.argv = sys.argv, [a for a in sys.argv if a not in ('-h', '--help')]      # the config would answer --help itself, and exit
with contextlib.redirect_stdout(io.StringIO()):       # the config greets every importer with a full page of its own defaults
    import config_jaxley as cfg
    from network_jaxley import _cell_area_cm2, _dend_area_cm2, _normalizing_factor, build_network, netcon_nearest_neighbors
    from run_simulation import pregenerate_poisson_spikes, set_initial_conditions
sys.argv = _argv

from features_jaxley import make_loss_fn
from optimization_targets import BLOWUP_RMS_MV, CHUNK_MS, FREE_BOUNDS, all_conductances

DTYPE = jnp.float32
RADIUS = 10                          # connection radius of the original model
SPIKE_THRESHOLD_MV = -25.0           # upward crossing = spike, in all four populations and in all three simulators
# Backprop needs a derivative, and a spike count has none. It gets the real count with the slope of a sigmoid count, 0.1 mV
# wide. For TC that sigmoid sits at -15 mV: at -25 it counts their burst plateaus twice.
SOFT_SPIKE_WIDTH_MV = 0.1
SOFT_THRESHOLD_MV = (-25.0, -25.0, -15.0, -25.0)      # PY, IN, TC, RE
SEGMENT_CHUNKS = 200                 # noise is sent to the GPU one simulated second at a time


def use_device(gpu):
    jax.config.update('jax_platform_name', 'gpu' if gpu else 'cpu')
    # config_jaxley has already picked a device from sys.argv on import, and JAX does not change its mind afterwards
    if gpu and jax.default_backend() != 'gpu':
        raise RuntimeError('JAX is on the CPU. Pass --gpu on the command line, and check nvidia-smi if you did.')


# ---------------------------------------------------------------------------------------------------------------------
# GD walks in an unbounded space w; a sigmoid folds it into the allowed log10 range, so no step can leave the map.
# ---------------------------------------------------------------------------------------------------------------------
_LOW, _RANGE = jnp.asarray(FREE_BOUNDS[:, 0], DTYPE), jnp.asarray(FREE_BOUNDS[:, 1] - FREE_BOUNDS[:, 0], DTYPE)


def to_log10(w):
    return _LOW + _RANGE * jax.nn.sigmoid(w)


def to_w(free_log10):
    p = jnp.clip((jnp.asarray(free_log10, DTYPE) - _LOW) / _RANGE, 1e-6, 1.0 - 1e-6)
    return jnp.log(p / (1.0 - p))


# ---------------------------------------------------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------------------------------------------------
def build_env(seed, small=False):
    """Builds the network once and returns everything the simulators need. small=True: 16 cells, for tests."""
    with contextlib.redirect_stdout(io.StringIO()):   # Jaxley reports each of 140 inputs individually. We believe it.
        return _build_env(seed, small)


def _build_env(seed, small):
    from jaxley.integrate import build_init_and_step_fn

    cfg.Npy, cfg.Ninh, cfg.Ntc, cfg.Nre = (10, 2, 2, 2) if small else (100, 20, 20, 20)
    cfg.N = cfg.Npy + cfg.Ninh + cfg.Ntc + cfg.Nre
    cfg.randSeed = seed                # draws the soma-dendrite resistances; the config default is another seed
    net, py, inh, tc, re = build_network()
    Npy, Ninh, Ntc, Nre = pops = tuple(len(cells) for cells in (py, inh, tc, re))
    params = cfg.current_state_params.copy()

    # Poisson input goes to the PY dendrites and to the thalamus
    driven = [(i, 1) for i in range(Npy)] + [(i, 0) for i in range(Npy + Ninh, sum(pops))]
    for cell, branch in driven:
        net.cell(cell).branch(branch).comp(0).stimulate(np.zeros(1, dtype=np.float32))

    def cylinder_area(cell):
        nodes = cell.branch(0).nodes
        return 2 * math.pi * float(nodes['radius'].iloc[0]) * float(nodes['length'].iloc[0]) * 1e-8

    area = dict(py_dend=_dend_area_cm2(py[0]), py_soma=_cell_area_cm2(py[0]), inh=_cell_area_cm2(inh[0]),
                tc=cylinder_area(tc[0]), re=cylinder_area(re[0]))
    set_initial_conditions(net, seed, *pops, params)

    # Record somata of all cells (spikes) and PY dendrites (EEG)
    for cell in range(Npy):
        net.cell(cell).branch(0).comp(0).record('v', verbose=False)
        net.cell(cell).branch(1).comp(0).record('v', verbose=False)
    for cell in range(Npy, sum(pops)):
        net.cell(cell).record('v', verbose=False)
    nodes = net.nodes.loc[net.recordings.rec_index.to_numpy()]
    is_dendrite = ((nodes['global_cell_index'] < Npy) & (nodes['local_branch_index'] == 1)).to_numpy()
    recorded = net.recordings.rec_index.to_numpy()

    # Total conductance per synapse (uS) = density * this factor
    def fan_in(n_pre, n_post):
        return float(np.clip((2 * RADIUS + 1) / (n_post / n_pre), 0, n_pre))

    uS = 1e6
    scale = np.array([
        area['inh'] * uS / _normalizing_factor(RADIUS, Npy, Ninh, remove_recurrent=False),      # PY->IN
        area['py_soma'] * uS / _normalizing_factor(RADIUS, Ninh, Npy, remove_recurrent=False),  # IN->PY
        area['inh'] * uS / fan_in(Ntc, Ninh),                                                  # TC->IN
        area['py_dend'] * uS / fan_in(Ntc, Npy),                                               # TC->PY
        area['py_dend'] * uS / _normalizing_factor(RADIUS, Npy, Npy, remove_recurrent=True),    # PY->PY
        area['tc'] * uS / fan_in(Npy, Ntc),                                                    # PY->TC
        area['re'] * uS / fan_in(Npy, Nre),                                                    # PY->RE
        area['re'] * uS / Ntc,                                                                 # TC->RE
        area['tc'] * uS / Nre,                                                                 # RE->TC
        area['re'] * uS / Nre,                                                                 # RE->RE
    ])

    def n_syn(n_pre, n_post, recurrent=False):
        return int(netcon_nearest_neighbors(2 * RADIUS, n_pre, n_post, recurrent).sum())

    count = [n_syn(Npy, Ninh), n_syn(Ninh, Npy), n_syn(Ntc, Ninh), n_syn(Ntc, Npy), n_syn(Npy, Npy, True),
             n_syn(Npy, Ntc), n_syn(Npy, Nre), Ntc * Nre, Nre * Ntc, Nre * Nre]

    # Poisson input: conductance jump per event and decay per time step
    dt = cfg.time_step
    n_driven = (Npy, Ntc, Nre)
    jump = [params['gext_PYdr'] * area['py_dend'] * uS, params['gext_TC'] * area['tc'] * uS, params['gext_RE'] * area['re'] * uS]
    decay = [math.exp(-dt / tau) for tau in (cfg.tau_PYdr, cfg.tau_TC, cfg.tau_RE)]

    net.to_jax()
    init_fn, step_fn = build_init_and_step_fn(net, solver='crank_nicolson')
    state0, base_params = init_fn([])
    env = dict(
        pops=pops, dt=dt, chunk_steps=int(round(CHUNK_MS / dt)), step_fn=step_fn, state0=state0, base_params=base_params,
        external_inds=net.external_inds.copy(), soma=jnp.asarray(recorded[~is_dendrite]), dend=jnp.asarray(recorded[is_dendrite]),
        syn_scale=scale, syn_count=count, n_driven=n_driven,
        jump=jnp.asarray(np.repeat(jump, n_driven), DTYPE), decay=jnp.asarray(np.repeat(decay, n_driven), DTYPE))
    del net, py, inh, tc, re
    gc.collect()
    return env


def poisson_noise(env, duration_ms, seed):
    """Background input of one noise seed, one bit per time step and synapse: (chunks, bytes, synapses), uint8.
    30 s take 52 MB this way. As float32 it would be over 1 GB, and we have 96 of these to run."""
    n_chunks = int(round(duration_ms / CHUNK_MS))
    n_steps = n_chunks * env['chunk_steps']
    events = np.zeros((n_steps, sum(env['n_driven'])), dtype=np.uint8)
    column = 0
    for k, (n, rate) in enumerate(zip(env['n_driven'], (cfg.baseline_PYdr, cfg.baseline_TC, cfg.baseline_RE)), start=1):
        for steps in pregenerate_poisson_spikes(n, rate, duration_ms, seed, seed_offset=k, dt=env['dt'], n_steps=n_steps):
            events[steps, column] = 1
            column += 1
    return np.packbits(events.reshape(n_chunks, env['chunk_steps'], -1), axis=1, bitorder='little')


def noise_batch(env, duration_ms, seeds):
    """Stacks one seed at a time. Holding two copies of 36 seeds once woke the kernel's OOM killer, and it was not amused."""
    batch = None
    for k, seed in enumerate(seeds):
        one = poisson_noise(env, duration_ms, seed)
        if batch is None:
            batch = np.empty((len(seeds),) + one.shape, one.dtype)
        batch[k] = one
    return batch


# ---------------------------------------------------------------------------------------------------------------------
# Dynamics, shared by the batch simulator below and by backprop_gradient.py
# ---------------------------------------------------------------------------------------------------------------------
def synaptic_params(env, log10_all):
    """Network parameters with the 10 log10 densities written into the synapses."""
    g = 10 ** log10_all * jnp.asarray(env['syn_scale'], DTYPE)
    PY_IN, IN_PY, TC_IN, TC_PY, PY_PY, PY_TC, PY_RE, TC_RE, RE_TC, RE_RE = range(10)
    fill = lambda *pathways: [jnp.full(env['syn_count'][q], g[q]) for q in pathways]
    params = dict(env['base_params'])
    params['AMPAD_gS'] = jnp.concatenate(fill(PY_PY, PY_IN))
    params['GABAAD_gS'] = jnp.concatenate(fill(IN_PY) + [params['GABAAD_gS'][env['syn_count'][IN_PY]:]])      # the rest is IN->IN
    params['AMPA_gS'] = jnp.concatenate(fill(TC_RE, TC_PY, TC_IN, PY_TC, PY_RE))
    params['GABAA_gS'] = jnp.concatenate(fill(RE_RE, RE_TC))
    return params


def make_step(env):
    """step((state, v_soma, drive), params, events) -> the same, one dt later."""
    ext, dt = env['external_inds'], env['dt']

    def step(carry, params, events):
        state, _, drive = carry
        drive = jax.lax.stop_gradient(env['decay'] * drive + events.astype(DTYPE) * env['jump'])
        state = env['step_fn'](state, params, {'i': drive * (0.0 - state['v'][ext['i']])}, ext, dt)
        return state, state['v'][env['soma']], drive
    return step


def initial_carry(env):
    return env['state0'], env['state0']['v'][env['soma']], jnp.zeros(sum(env['n_driven']), DTYPE)


def unpack_events(env, packed):
    bits = (packed[:, None, :] >> jnp.arange(8, dtype=jnp.uint8)[None, :, None]) & jnp.uint8(1)
    return bits.reshape(-1, packed.shape[-1])[:env['chunk_steps']]


def per_population(env, x):
    edges = np.cumsum([0, *env['pops']])
    return jnp.stack([x[a:b].sum() for a, b in zip(edges[:-1], edges[1:])])


def hard_spikes(v, v_before):
    return ((v >= SPIKE_THRESHOLD_MV) & (v_before < SPIKE_THRESHOLD_MV)).astype(DTYPE)


def spikes_with_slope(env, v, v_before):
    """Value: the real spikes. Derivative: that of the smooth count."""
    threshold = jnp.repeat(jnp.array(SOFT_THRESHOLD_MV, DTYPE), jnp.array(env['pops']), total_repeat_length=sum(env['pops']))
    soft = (jax.nn.sigmoid((v - threshold) / SOFT_SPIKE_WIDTH_MV) * jax.nn.sigmoid((threshold - v_before) / SOFT_SPIKE_WIDTH_MV))
    return jax.lax.stop_gradient(hard_spikes(v, v_before) - soft) + soft


# ---------------------------------------------------------------------------------------------------------------------
# Batch simulator (forward only)
# ---------------------------------------------------------------------------------------------------------------------
class BatchSimulator:
    """sim(X, noise) runs one network per row, all in parallel. This is where the GPU earns its electricity."""

    def __init__(self, env, duration_ms):
        self.env, self.duration_ms = env, duration_ms
        step = make_step(env)

        def chunk(carry_params, packed):
            carry, params = carry_params

            def body(c, events):
                carry, spikes, eeg = c
                new = step(carry, params, events)
                return (new, spikes + per_population(env, hard_spikes(new[1], carry[1])), eeg + jnp.sum(new[0]['v'][env['dend']])), None

            (carry, spikes, eeg), _ = jax.lax.scan(body, (carry, jnp.zeros(4, DTYPE), jnp.float32(0)), unpack_events(env, packed))
            return (carry, params), (spikes, eeg / env['chunk_steps'])

        def segment(log10_all, carry, packed):
            (carry, _), out = jax.lax.scan(chunk, (carry, synaptic_params(env, log10_all)), packed)
            return carry, out

        loss_fn = make_loss_fn(duration_ms, env['pops'])
        self._segment = jax.jit(jax.vmap(segment))
        self._features = jax.jit(jax.vmap(lambda eeg, spikes: loss_fn(eeg, spikes, spikes[:, 2])[1]))

    def record(self, free_log10, noise, noise_index):
        """free_log10 (N, 5), noise (seeds, chunks, bytes, synapses), noise_index (N,): which seed each run gets.
        Returns the raw recordings: spike counts (N, chunks, 4 populations) and EEG (N, chunks)."""
        X = jnp.asarray(np.array([all_conductances(x) for x in free_log10]), DTYPE)
        carry = jax.tree_util.tree_map(lambda a: jnp.broadcast_to(a, (len(X),) + jnp.shape(a)), initial_carry(self.env))
        spikes, eeg = [], []
        for start in range(0, noise.shape[1], SEGMENT_CHUNKS):
            carry, out = self._segment(X, carry, jnp.asarray(noise[noise_index, start:start + SEGMENT_CHUNKS]))
            s, e = jax.device_get(out)
            spikes.append(s)
            eeg.append(e)
        return np.concatenate(spikes, axis=1), np.concatenate(eeg, axis=1)

    def __call__(self, free_log10, noise, noise_index):
        """Arguments as in record(). Returns a dict of arrays with one entry per run: features, 'loss' and its parts, 'eeg', and
        'blowup'. A numerical blow-up counts as a failed run (loss = nan), for the GA and for GD alike."""
        spikes, eeg = self.record(free_log10, noise, noise_index)
        f = {k: np.array(v, np.float64) for k, v in jax.device_get(self._features(jnp.asarray(eeg), jnp.asarray(spikes))).items()}
        rms = np.stack([f[f'rms_{wave}_{state}'] for wave in ('slow', 'fast') for state in ('I', 'C')])
        f['blowup'] = ~np.isfinite(f['loss']) | ~(rms < BLOWUP_RMS_MV).all(axis=0)
        for key, value in f.items():
            if key not in ('blowup', 'states'):
                value[f['blowup']] = np.nan
        f['states'], f['eeg'] = f['states'].astype(np.int8), eeg.astype(np.float32)
        return f
