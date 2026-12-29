"""Rates, waves, switch time and loss in JAX (Jaxley GA and GD). The NumPy twin is features_numpy.py; tests keep them honest."""
import jax
import jax.numpy as jnp
from scipy.signal import butter

from optimization_targets import (CHUNK_MS, EEG_TARGETS, FAST_BAND_HZ, POP_SIZES, POPULATION_WEIGHTS, POPULATIONS, RATE_WEIGHTS, SLOW_BAND_HZ,
                                  STATE_DETECTION, SWITCH_WEIGHT, TARGET_RATES, protocol_times)
from state_detection import detect_states_from_chunks_jax, switch_time_s

EEG_FS = 1000.0 / CHUNK_MS


def bandpass_coeffs(band_hz, fs=EEG_FS):
    """2nd-order Butterworth band-pass as second-order sections."""
    return jnp.array(butter(2, [f / (0.5 * fs) for f in band_hz], btype='band', output='sos'), dtype=jnp.float32)


def _sosfilt(sos, x, first):
    """One pass of scipy.signal.sosfilt, started from sosfilt_zi scaled by the first sample."""
    y, scale = x, jnp.ones((), dtype=x.dtype)
    for b0, b1, b2, _, a1, a2 in sos:
        steady = scale * (b0 + b1 + b2) / (1.0 + a1 + a2)

        def step(z, x_t):
            y_t = b0 * x_t + z[0]
            return (b1 * x_t - a1 * y_t + z[1], b2 * x_t - a2 * y_t), y_t

        _, y = jax.lax.scan(step, ((steady - b0 * scale) * first, (b2 * scale - a2 * steady) * first), y)
        scale = steady
    return y


def bandpass(sos, x):
    """Zero-phase filter, same padding and start values as scipy.signal.sosfiltfilt."""
    pad = 3 * (2 * sos.shape[0] + 1)
    ext = jnp.concatenate([2.0 * x[0] - x[1:pad + 1][::-1], x, 2.0 * x[-1] - x[-pad - 1:-1][::-1]])
    forward = _sosfilt(sos, ext, ext[0])
    return _sosfilt(sos, forward[::-1], forward[-1])[::-1][pad:-pad]


def band_violation(x, band):
    """Log-scale distance outside the band in half-bandwidths, plus a faint pull (at most 0.05) to its centre.
    Above 5 it grows only logarithmically, so one hopeless run cannot eat the whole average."""
    low, high = jnp.log10(band[0]), jnp.log10(band[1])
    lx, half, centre = jnp.log10(jnp.maximum(x, 1e-12)), (high - low) / 2.0, (high + low) / 2.0
    v = (jnp.maximum(0.0, jnp.maximum((low - lx) / half, (lx - high) / half))
         + 0.05 * jnp.minimum(1.0, ((lx - centre) / half) ** 2))
    return jnp.where(v < 5.0, v, 5.0 + jnp.log1p(jnp.maximum(v, 5.0) - 5.0))


def make_loss_fn(duration_ms, pop_sizes=POP_SIZES):
    """Returns f(eeg, counts_for_rates, tc_spikes) -> (loss, features) for one run.

    eeg (chunks,), counts_for_rates (chunks, 4) for PY, IN, TC, RE, tc_spikes (chunks,) for the state detector.
    They hold the same numbers; backprop's copy for the rates also carries a derivative."""
    i0, i1, c0, c1, sw_lo, sw_hi = protocol_times(duration_ms)
    window = {'I': slice(int(i0 / CHUNK_MS), int(i1 / CHUNK_MS)), 'C': slice(int(c0 / CHUNK_MS), int(c1 / CHUNK_MS))}
    seconds = {'I': (i1 - i0) / 1000.0, 'C': (c1 - c0) / 1000.0}
    slow_sos, fast_sos = bandpass_coeffs(SLOW_BAND_HZ), bandpass_coeffs(FAST_BAND_HZ)

    def loss_fn(eeg, counts_for_rates, tc_spikes):
        f = {}
        # Firing rates
        errors, squared = {'I': 0.0, 'C': 0.0}, 0.0
        for state in ('I', 'C'):
            counts = counts_for_rates[window[state]].sum(axis=0)
            for k, (pop, n) in enumerate(zip(POPULATIONS, pop_sizes)):
                target = TARGET_RATES[f'{pop}_{state}']
                rate = counts[k] / (n * seconds[state])
                f[f'r_{pop.lower()}_{state}'] = rate
                off = jnp.abs(rate - target) / target
                errors[state] += POPULATION_WEIGHTS[pop] * off
                squared += POPULATION_WEIGHTS[pop] * off ** 2

        # Slow (0.1-1 Hz) and fast (8-20 Hz) waves
        eeg = eeg - jnp.mean(eeg)
        slow, fast = bandpass(slow_sos, eeg), bandpass(fast_sos, eeg)
        for state in ('I', 'C'):
            for name, wave in (('slow', slow), ('fast', fast)):
                f[f'rms_{name}_{state}'] = jnp.sqrt(jnp.mean(wave[window[state]] ** 2) + 1e-12)
        f['slow_I_slow_C'] = f['rms_slow_I'] / jnp.maximum(f['rms_slow_C'], 1e-6)

        # When did it switch?
        states, f['c_fraction'], f['n_transitions'], _ = detect_states_from_chunks_jax(tc_spikes, CHUNK_MS, **STATE_DETECTION)
        f['states'] = states
        f['switch_s'] = switch_time_s(states, i0, c1)
        seconds_off = jnp.maximum(0.0, jnp.maximum(sw_lo / 1000.0 - f['switch_s'], f['switch_s'] - sw_hi / 1000.0))

        # The loss, in four parts that add up to the total
        v2 = {key: t['weight'] * band_violation(f[t['feature']], t['band']) ** 2 for key, t in EEG_TARGETS.items()}
        f['loss_rate'] = RATE_WEIGHTS['I'] * errors['I'] + RATE_WEIGHTS['C'] * errors['C'] + RATE_WEIGHTS['squared'] * squared
        f['loss_slow'] = v2['slow_I'] + v2['slow_C'] + v2['slow_ratio']
        f['loss_fast'] = v2['fast_I'] + v2['fast_C']
        f['loss_switch'] = SWITCH_WEIGHT * seconds_off
        f['loss'] = f['loss_rate'] + f['loss_slow'] + f['loss_fast'] + f['loss_switch']
        return f['loss'], f

    return loss_fn
