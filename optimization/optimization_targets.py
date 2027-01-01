"""
The one place that says what "a good anesthetised brain" means.

Every optimizer (NEURON, Brian2 and Jaxley GA, Jaxley GD) imports its parameters, windows, targets and loss weights from
here. GA and GD minimise the SAME loss, switch-time term included: compare them on different losses and you have measured
the losses, not the methods. Change a number here and it changes for everyone, which is the point.
"""
import numpy as np

# ---------------------------------------------------------------------------------------------------------------------
# 1. Conductances (log10 of S/cm2). The index order is wired into the simulators: do not shuffle.
# ---------------------------------------------------------------------------------------------------------------------
_CONDUCTANCES = [
    # name            published  bounds
    ('gAMPA_PY_IN',   -3.00000, (-5.0, -2.0)),
    ('gGABAA_IN_PY',  -4.00000, (-5.0, -3.0)),
    ('gAMPA_TC_IN',   -4.00000, (-5.0, -3.0)),
    ('gAMPA_TC_PY',   -5.30103, (-6.0, -4.0)),
    ('gAMPA_PY_PY',   -5.30103, (-6.0, -4.0)),
    # Frozen from here on. They live in the model and in this table, and stay out of the logs and results.
    ('gAMPA_PY_TC',   -3.39794, (-5.0, -3.0)),
    ('gAMPA_PY_RE',   -3.69897, (-5.0, -3.0)),
    ('gAMPA_TC_RE',   -3.39794, (-5.0, -3.0)),
    ('gGABAA_RE_TC',  -4.00000, (-5.0, -3.0)),
    ('gGABAA_RE_RE',  -4.00000, (-5.0, -3.0)),
]
PARAM_NAMES = [name for name, _, _ in _CONDUCTANCES]
PARAM_DEFAULTS = np.array([published for _, published, _ in _CONDUCTANCES], dtype=np.float32)
PARAM_BOUNDS = np.array([bounds for _, _, bounds in _CONDUCTANCES], dtype=np.float32)

FREE_PARAMS = [0, 1, 2, 3, 4]
FROZEN_PARAMS = [5, 6, 7, 8, 9]
FREE_NAMES = [PARAM_NAMES[i] for i in FREE_PARAMS]
FREE_LABELS = ['PY->IN', 'IN->PY', 'TC->IN', 'TC->PY', 'PY->PY']
FREE_DEFAULTS = PARAM_DEFAULTS[FREE_PARAMS]
FREE_BOUNDS = PARAM_BOUNDS[FREE_PARAMS]

# Both optimizers can start from the published values or from random ones. Random values are uniform in log10 over the middle
# 80% of each range: gradient descent moves in small steps near a bound, and would spend its budget on leaving the corner.
STARTS = ('published', 'random')
RANDOM_START_MARGIN = 0.10


def random_points(n, rng):
    low, span = FREE_BOUNDS[:, 0].astype(float), (FREE_BOUNDS[:, 1] - FREE_BOUNDS[:, 0]).astype(float)
    return low + span * rng.uniform(RANDOM_START_MARGIN, 1 - RANDOM_START_MARGIN, (n, len(FREE_PARAMS)))


def all_conductances(free_log10):
    """5 free log10 values -> all 10, with the frozen ones at their published values."""
    full = PARAM_DEFAULTS.copy()
    full[FREE_PARAMS] = free_log10
    return full


def times_published(free_log10):
    """5 free log10 values -> multiples of the published conductance (1 = as in the paper)."""
    return 10.0 ** (np.asarray(free_log10, float) - np.asarray(FREE_DEFAULTS, float))


# ---------------------------------------------------------------------------------------------------------------------
# 2. Protocol: a 30 s run that should sit in I, switch once, and settle in C.
#
#    0   3 -- I -- 6 ~~~~~~~~ switch here ~~~~~~~~ 21  23 -- C -- 26      30 s
#
#    The I state has settled by 3 s. The switch comes at random, about 10 to 20% of the waiting networks per second, so it
#    gets as much room as we can afford. 21 to 23 s: slow waves have mostly died down 2 s after it (170 mV -> 83 mV). The last
#    4 s are not scored: the band-pass filter makes things up near the end, and a network may slip back into I.
# ---------------------------------------------------------------------------------------------------------------------
DURATION_MS = 30000.0
I_WINDOW_MS = (3000.0, 6000.0)
C_WINDOW_MS = (23000.0, 26000.0)
SWITCH_BAND_MS = (6000.0, 21000.0)
CHUNK_MS = 5.0                       # simulator output bin: spike counts and mean EEG, so the EEG is sampled at 200 Hz
DEFAULT_SEED = 23
STEPS = 24                           # GA generations = GD iterations (stage 0 included), 48 simulations each


def protocol_times(duration_ms=DURATION_MS):
    """(I start, I end, C start, C end, earliest switch, latest switch) in ms, on the 5 ms grid.
    Runs of another length (unit tests, really) get the same protocol squeezed to fit."""
    scale = duration_ms / DURATION_MS
    return tuple(round(t * scale / CHUNK_MS) * CHUNK_MS for t in (*I_WINDOW_MS, *C_WINDOW_MS, *SWITCH_BAND_MS))


# ---------------------------------------------------------------------------------------------------------------------
# 3. Targets and loss weights
# ---------------------------------------------------------------------------------------------------------------------
POPULATIONS = ('PY', 'IN', 'TC', 'RE')
POP_SIZES = (100, 20, 20, 20)

# Mean firing rates of the original model (Soplata et al. 2023), Hz
TARGET_RATES = {
    'PY_I': 6.32,  'PY_C': 7.46,
    'IN_I': 15.55, 'IN_C': 29.95,
    'TC_I': 3.23,  'TC_C': 16.22,
    'RE_I': 23.01, 'RE_C': 49.30,
}
# Rate loss = sum over the eight rates of  population weight * (state weight * |relative error| + squared * (relative error)^2)
RATE_WEIGHTS = {'I': 1.5, 'C': 1.5, 'squared': 1.0}
# IN counts three times: less PY->IN lowers IN but also delays the switch, and with equal weights the two cancelled at 25 Hz.
POPULATION_WEIGHTS = {'PY': 1.0, 'IN': 3.0, 'TC': 1.0, 'RE': 1.0}

# EEG terms: weight * v^2, where v is the log-scale distance from the band, in half-bandwidths.
SLOW_BAND_HZ = (0.1, 1.0)
FAST_BAND_HZ = (8.0, 20.0)
EEG_TARGETS = {
    #  key             feature           band            weight  label
    'slow_I':     dict(feature='rms_slow_I',    band=(250.0, 450.0), weight=1.5, label='slow wave in I (mV)'),
    'slow_C':     dict(feature='rms_slow_C',    band=(50.0, 100.0),  weight=1.5, label='slow wave in C (mV)'),   # Fig. 3: 86 mV
    'slow_ratio': dict(feature='slow_I_slow_C', band=(2.5, 4.5),     weight=2.0, label='slow wave I/C ratio'),
    # Fig. 3 shows about 25 mV, but the slow wave covers half the trace: hence the modest weight.
    'fast_I':     dict(feature='rms_fast_I',    band=(20.0, 40.0),   weight=1.5, label='fast wave in I (mV)'),
    # Weight 5, not 0.5: at 35 mV a polite penalty was politely ignored, and TC->PY never climbed. Band: Fig. 3 (~66 mV).
    # Starts 10 mV above the pass rule below: the penalty fades near the edge, so GD stops about 5 mV short of it
    # (limit 45: 41 mV, limit 55: 50 mV). Aim a little higher than you need to jump.
    'fast_C':     dict(feature='rms_fast_C',    band=(55.0, 95.0),   weight=5.0, label='fast wave in C (mV)'),
}
# Linear in the seconds outside SWITCH_BAND_MS. The squared version let two late seeds shout down the other fourteen.
SWITCH_WEIGHT = 1.0

TARGET_LOSS = 1.0                    # good enough to stop early
BLOWUP_RMS_MV = 2000.0               # above this the solver has left the building; brains stay below ~1200 mV here

# ---------------------------------------------------------------------------------------------------------------------
# 4. State detection and the pass/fail rule. The rule is only for reporting: no optimizer ever sees it. Its fast C band is
#    45 to 90 mV on purpose; the loss aims for 55 to 95 (see above).
# ---------------------------------------------------------------------------------------------------------------------
STATE_DETECTION = dict(window_size_ms=1500.0, step_size_ms=200.0, gap_threshold_ms=200.0, dwell_time_ms=600.0)
VERDICT_LIMITS = dict(tc_I_below=10.0, slow_I_above=200.0, tc_C_above=13.0, slow_C_below=150.0, fast_I=(20.0, 40.0), fast_C=(45.0, 90.0))


def verdict(f):
    """Which runs did it? f: features, scalars or one value per run -> dict of booleans of the same shape.
    'everything' = both states where they should be, each with fast waves of the right size."""
    g, lim = (lambda key: np.asarray(f[key], float)), VERDICT_LIMITS
    in_I = (g('r_tc_I') < lim['tc_I_below']) & (g('rms_slow_I') >= lim['slow_I_above'])
    in_C = (g('r_tc_C') >= lim['tc_C_above']) & (g('rms_slow_C') <= lim['slow_C_below'])
    fast = np.logical_and.reduce([(g(f'rms_{k}') >= lim[k][0]) & (g(f'rms_{k}') <= lim[k][1]) for k in ('fast_I', 'fast_C')])
    return {'I': in_I, 'C': in_C, 'both': in_I & in_C, 'everything': in_I & in_C & fast}
