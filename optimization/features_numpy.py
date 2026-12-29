"""Rates, waves, switch time and loss in NumPy/SciPy (NEURON and Brian2 GA): the same numbers as features_jaxley.py,
computed from exact spike times instead of 5 ms bins. The EEG comes in 5 ms means, as in Jaxley: another sampling interval
shifts the slow wave by several percent."""
import math

import numpy as np
from scipy.signal import butter, sosfiltfilt

from optimization_targets import (EEG_TARGETS, FAST_BAND_HZ, POPULATION_WEIGHTS, POPULATIONS, RATE_WEIGHTS, SLOW_BAND_HZ, STATE_DETECTION,
                                  SWITCH_WEIGHT, TARGET_RATES, protocol_times)
from state_detection import detect_states_numpy, switch_time_s


def bandpass(x, band_hz, fs):
    return sosfiltfilt(butter(2, [f / (0.5 * fs) for f in band_hz], btype='band', output='sos'), x)


def band_violation(x, band):
    """See features_jaxley.band_violation."""
    low, high = math.log10(band[0]), math.log10(band[1])
    lx, half, centre = math.log10(max(x, 1e-12)), (high - low) / 2.0, (high + low) / 2.0
    v = max(0.0, (low - lx) / half, (lx - high) / half) + 0.05 * min(1.0, ((lx - centre) / half) ** 2)
    return v if v < 5.0 else 5.0 + math.log1p(v - 5.0)


def loss_and_features(spike_times, spike_ids, eeg_time, eeg, pop_sizes, duration_ms):
    """One run -> (loss, features). Times in ms; cell ids run PY, IN, TC, RE."""
    times, ids = np.asarray(spike_times, float), np.asarray(spike_ids)
    eeg_time, eeg = np.asarray(eeg_time, float), np.asarray(eeg, float)
    i0, i1, c0, c1, sw_lo, sw_hi = protocol_times(duration_ms)
    window = {'I': (i0, i1), 'C': (c0, c1)}
    first_id = np.cumsum([0, *pop_sizes])
    f, errors, squared = {}, {'I': 0.0, 'C': 0.0}, 0.0

    for state, (start, end) in window.items():
        counts, _ = np.histogram(ids[(times >= start) & (times < end)], bins=first_id - 0.5)
        for k, (pop, n) in enumerate(zip(POPULATIONS, pop_sizes)):
            target = TARGET_RATES[f'{pop}_{state}']
            rate = counts[k] / (n * (end - start) / 1000.0)
            f[f'r_{pop.lower()}_{state}'] = float(rate)
            off = abs(rate - target) / target
            errors[state] += POPULATION_WEIGHTS[pop] * off
            squared += POPULATION_WEIGHTS[pop] * off ** 2

    fs = 1000.0 / (eeg_time[1] - eeg_time[0])
    eeg = eeg - eeg.mean()
    waves = {'slow': bandpass(eeg, SLOW_BAND_HZ, fs), 'fast': bandpass(eeg, FAST_BAND_HZ, fs)}
    for state, (start, end) in window.items():
        inside = (eeg_time >= start) & (eeg_time < end)
        for name, wave in waves.items():
            f[f'rms_{name}_{state}'] = float(np.sqrt(np.mean(wave[inside] ** 2) + 1e-12))
    f['slow_I_slow_C'] = f['rms_slow_I'] / max(f['rms_slow_C'], 1e-6)

    states, c_fraction, n_transitions, _ = detect_states_numpy(times, ids, *pop_sizes[:3], duration_ms=duration_ms, **STATE_DETECTION)
    f['states'], f['c_fraction'], f['n_transitions'] = np.asarray(states, float), float(c_fraction), float(n_transitions)
    f['switch_s'] = float(switch_time_s(f['states'], i0, c1))
    seconds_off = max(0.0, sw_lo / 1000.0 - f['switch_s'], f['switch_s'] - sw_hi / 1000.0)

    v2 = {key: t['weight'] * band_violation(f[t['feature']], t['band']) ** 2 for key, t in EEG_TARGETS.items()}
    f['loss_rate'] = float(RATE_WEIGHTS['I'] * errors['I'] + RATE_WEIGHTS['C'] * errors['C'] + RATE_WEIGHTS['squared'] * squared)
    f['loss_slow'] = v2['slow_I'] + v2['slow_C'] + v2['slow_ratio']
    f['loss_fast'] = v2['fast_I'] + v2['fast_C']
    f['loss_switch'] = SWITCH_WEIGHT * seconds_off
    f['loss'] = f['loss_rate'] + f['loss_slow'] + f['loss_fast'] + f['loss_switch']
    return f['loss'], f
