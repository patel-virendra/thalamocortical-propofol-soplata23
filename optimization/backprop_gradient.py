"""
Truncated backpropagation through time: the textbook way to train a differentiable simulator, and our control group.

It differentiates inside the I and C windows, cutting the graph every HORIZON_CHUNKS * 5 ms. It runs, it is fast per seed,
and on this network it does not find the way down: 10 ms is too short to see a state switch that takes seconds, and at
50 ms chaos has already inflated the gradient to a million. That failure is a result, so it is kept, tested and logged in the
same format as the method that works.
"""
import numpy as np
import jax
import jax.numpy as jnp

from features_jaxley import make_loss_fn
from forward_gradient import mean_and_se
from jaxley_simulator import (DTYPE, hard_spikes, initial_carry, make_step, per_population, spikes_with_slope, synaptic_params,
                              to_log10, unpack_events)
from optimization_targets import CHUNK_MS, FREE_PARAMS, PARAM_DEFAULTS, protocol_times

HORIZON_CHUNKS = 2                   # 2 x 5 ms. At 20 (100 ms) per-seed gradients reach 1e14 to 1e18, with a random sign
SEED_CLIP = 1.0                      # each seed's gradient is clipped to this norm, so one exploding seed gets one vote
SUBCHUNK_STEPS = 50                  # checkpointing granularity: about 10x less memory for one extra forward pass
stop = lambda tree: jax.tree_util.tree_map(jax.lax.stop_gradient, tree)


def make_backprop_loss(env, duration_ms):
    """f(w, packed noise of one seed) -> (loss of each part [rate, EEG and timing], features)."""
    step, n_steps = make_step(env), env['chunk_steps']
    loss_fn = make_loss_fn(duration_ms, env['pops'])
    i0, i1, c0, c1 = (int(t / CHUNK_MS) for t in protocol_times(duration_ms)[:4])
    free = jnp.asarray(FREE_PARAMS)

    def simulate_steps(params, carry, events, soft):
        """Some time steps -> carry, (spikes per population for the rates, real TC spikes, summed EEG)."""
        def body(c, ev):
            carry, spikes, tc, eeg = c
            new = step(carry, params, ev)
            real = per_population(env, hard_spikes(new[1], carry[1]))
            spikes = spikes + (per_population(env, spikes_with_slope(env, new[1], carry[1])) if soft else real)
            return (new, spikes, tc + jax.lax.stop_gradient(real[2]), eeg + jnp.sum(new[0]['v'][env['dend']])), None
        (carry, *out), _ = jax.lax.scan(body, (carry, jnp.zeros(4, DTYPE), jnp.float32(0), jnp.float32(0)), events)
        return carry, tuple(out)

    def loss(w, noise):
        params = synaptic_params(env, jnp.asarray(PARAM_DEFAULTS, DTYPE).at[free].set(to_log10(w)))
        frozen_params = stop(params)

        def plain_chunk(carry, packed):
            carry, out = simulate_steps(frozen_params, stop(carry), unpack_events(env, packed), soft=False)
            return stop(carry), stop(out)

        @jax.checkpoint
        def learning_chunk(carry, packed):
            events = unpack_events(env, packed)
            blocks = events.reshape(-1, SUBCHUNK_STEPS, events.shape[-1])
            carry, out = jax.lax.scan(jax.checkpoint(lambda c, ev: simulate_steps(params, c, ev, soft=True)), carry, blocks)
            return carry, jax.tree_util.tree_map(lambda a: a.sum(axis=0), out)

        def learning_window(carry, packed):
            blocks = packed.reshape(-1, HORIZON_CHUNKS, *packed.shape[1:])
            carry, out = jax.lax.scan(lambda c, b: jax.lax.scan(learning_chunk, stop(c), b), carry, blocks)
            return carry, jax.tree_util.tree_map(lambda a: a.reshape(-1, *a.shape[2:]), out)

        carry, pieces = initial_carry(env), []
        for run, a, b in ((_scan(plain_chunk), 0, i0), (learning_window, i0, i1), (_scan(plain_chunk), i1, c0),
                          (learning_window, c0, c1), (_scan(plain_chunk), c1, noise.shape[0])):
            if b > a:
                carry, out = run(carry, noise[a:b])
                pieces.append(out)
        spikes, tc, eeg = (jnp.concatenate(x) for x in zip(*pieces))
        total, f = loss_fn(eeg / n_steps, spikes, tc)
        f['eeg'] = eeg / n_steps
        return jnp.stack([f['loss_rate'], total - f['loss_rate']]), f

    return loss


def _scan(chunk):
    return lambda carry, noise: jax.lax.scan(chunk, carry, noise)


class BackpropGradient:
    """estimate = BackpropGradient(env, noise, duration_ms, balance)(w).

    balance=False: one gradient of the total loss per seed. balance=True: separate gradients for the rate terms and for the
    EEG and timing terms, clipped separately and added with equal weight, so neither side can shout the other down. The loss is
    the same either way."""

    def __init__(self, env, noise, duration_ms, balance=False):
        loss, self.balance, self.noise = make_backprop_loss(env, duration_ms), balance, jnp.asarray(noise)
        self.runs_per_step = len(noise)

        def gradients(w, one_noise):
            parts, pullback, f = jax.vjp(lambda x: loss(x, one_noise), w, has_aux=True)
            votes = jnp.eye(2, dtype=DTYPE) if balance else jnp.ones((1, 2), DTYPE)
            return f, jnp.stack([pullback(v)[0] for v in votes])

        self._gradients = jax.jit(jax.vmap(gradients, in_axes=(None, 0)))

    def __call__(self, w):
        f, g = jax.device_get(self._gradients(jnp.asarray(w, DTYPE), self.noise))
        f = {k: np.array(v, np.float32 if k == 'eeg' else np.float64) for k, v in f.items()}
        g = np.asarray(g, np.float64)                                         # (seeds, groups, 5)
        usable = np.isfinite(g).all(axis=2) & np.isfinite(f['loss'])[:, None]
        norm = np.linalg.norm(np.where(np.isfinite(g), g, 0.0), axis=2)
        clipped = np.where(usable[..., None], g, 0.0) * np.minimum(1.0, SEED_CLIP / (norm + 1e-30))[..., None]
        grad_w = (clipped.sum(axis=0) / np.maximum(usable.sum(axis=0), 1)[:, None]).mean(axis=0)
        f['states'], f['blowup'] = f['states'].astype(np.int8), ~np.isfinite(f['loss'])
        loss, loss_se = mean_and_se(f['loss'])
        return dict(
            loss=loss if len(g) > 1 else float(f['loss'][0]), loss_se=loss_se, n_runs=int(np.isfinite(f['loss']).sum()),
            n_planned=len(g), grad_w=grad_w, centre=f,
            details=dict(seed_gradients=g, seed_gradient_norms=norm, seed_gradient_usable=usable,
                         groups=('rate', 'eeg_and_timing') if self.balance else ('total',)))
