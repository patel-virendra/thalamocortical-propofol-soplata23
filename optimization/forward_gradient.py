"""
Forward gradients: poke every conductance, watch what the network does, step downhill.

Each conductance is raised and lowered by STEP_LOG10 with the same noise seeds on both sides, and the loss differences
become slopes. No backpropagation, so chaos has nothing to amplify: averaging over seeds happens before the derivative
instead of after it.
"""
import numpy as np
import jax

from jaxley_simulator import to_log10
from optimization_targets import FREE_BOUNDS, FREE_PARAMS, SWITCH_BAND_MS

STEP_LOG10 = 0.15                    # a factor of 1.41 up and down. At 0.30 both probes of IN->PY land outside the good region
SEEDS_PER_SIDE = 4
TERMS = ('rate', 'slow', 'fast', 'switch')
N_FREE = len(FREE_PARAMS)


def design(theta, n_centre, n_side=SEEDS_PER_SIDE, h=STEP_LOG10):
    """The list of simulations: points (N, 5), noise seed index (N,), moved conductance (N,; -1 = none), side (N,; 0, +1, -1)."""
    X, seed, moved, side = [theta] * n_centre, list(range(n_centre)), [-1] * n_centre, [0] * n_centre
    for p in range(N_FREE):
        for s in (1, -1):
            x = theta.copy()
            x[p] = np.clip(theta[p] + s * h, *FREE_BOUNDS[p])      # one-sided if the point already leans on a bound
            X += [x] * n_side
            seed += list(range(n_side))
            moved += [p] * n_side
            side += [s] * n_side
    return np.array(X), np.array(seed), np.array(moved), np.array(side)


def plain_slopes(loss, X, moved, side):
    """Mean(up) - mean(down) per log10 unit, with its standard error. Failed runs are skipped; a side with none left gives 0."""
    slope, se = np.zeros(N_FREE), np.full(N_FREE, np.nan)
    for p in range(N_FREE):
        up, down = ((moved == p) & (side == s) & np.isfinite(loss) for s in (1, -1))
        if up.any() and down.any():
            distance = X[up][0, p] - X[down][0, p]
            slope[p] = (loss[up].mean() - loss[down].mean()) / distance
            if min(up.sum(), down.sum()) > 1:
                se[p] = np.sqrt(loss[up].var(ddof=1) / up.sum() + loss[down].var(ddof=1) / down.sum()) / distance
    return slope, se


def _least_squares(A, y):
    """Coefficients and heteroscedasticity-robust (HC1) standard errors."""
    P = np.linalg.pinv(A)
    b = P @ y
    r = y - A @ b
    return b, np.sqrt(((P * r) ** 2).sum(1) * len(y) / max(len(y) - A.shape[1], 1))


def timing_slopes(terms, switch_s, X, theta, band=tuple(t / 1000.0 for t in SWITCH_BAND_MS)):
    """Slopes with the effect of switch timing taken out: (4, 5) slopes, (4, 5) standard errors, timing summary.

    Rate, slow, fast: slope between runs that switched at the SAME time. One regression per loss term over all runs: a curve
    in switch time (piecewise linear, knots at the band edges) plus one slope per conductance.
    Switch: the same curves, plus the switch loss itself, say what each switch time costs. The slope of that cost counts every
    run, so it also pulls in the ones that switch far too early or never. Steering only the mean switch time (until 29 December)
    left GD stuck where the average was fine and 7 runs in 10 were not.

    Why bother: raising TC->PY repairs the fast waves but also delays the switch. Late runs score badly, the two effects
    cancel in the total loss, and GD sits there convinced it has arrived."""
    ok = np.isfinite(terms).all(axis=1) & np.isfinite(switch_s)
    slope, se = np.zeros((4, N_FREE)), np.full((4, N_FREE), np.nan)
    T, t, D = terms[ok], np.asarray(switch_s, float)[ok], (X - theta)[ok]
    if len(t) <= N_FREE + 5:
        return slope, se, dict(mean=np.nan, se=np.nan, per_log10=np.zeros(N_FREE))
    moved = np.abs(D).sum(axis=0) > 0
    one = np.ones(len(t))

    curve = np.c_[t - t.mean(), np.maximum(t - band[0], 0), np.maximum(t - band[1], 0)]
    cost = T[:, 3].copy()                                                     # of switching when it did, per run
    for k in range(3):
        b, e = _least_squares(np.c_[D, one, curve], T[:, k])
        cost += curve @ b[-3:]
        slope[k, moved], se[k, moved] = b[:N_FREE][moved], e[:N_FREE][moved]

    b, e = _least_squares(np.c_[D, one], cost)
    slope[3, moved], se[3, moved] = b[:N_FREE][moved], e[:N_FREE][moved]
    b, e = _least_squares(np.c_[D, one], t)                                   # for the records only
    return slope, se, dict(mean=float(b[-1]), se=float(e[-1]), per_log10=np.where(moved, b[:N_FREE], 0.0))


def combine_terms(slope, se):
    """Sum over the loss terms, each slope multiplied by max(0, 1 - (se/slope)^2): clear ones count, noise fades out."""
    with np.errstate(divide='ignore', invalid='ignore'):
        keep = np.clip(1.0 - (se / slope) ** 2, 0.0, 1.0)
    return (slope * np.where(np.isfinite(keep), keep, np.where(np.isfinite(se), 0.0, 1.0))).sum(axis=0)


def mean_and_se(loss):
    ok = loss[np.isfinite(loss)]
    if len(ok) < 2:
        return float('nan'), float('nan')
    return float(ok.mean()), float(ok.std(ddof=1) / np.sqrt(len(ok)))


class ForwardGradient:
    """estimate = ForwardGradient(simulator, noise)(w). `noise` holds the seeds used at the current point."""

    def __init__(self, simulator, noise, step_log10=None):
        self.simulator, self.noise, self.step_log10 = simulator, noise, step_log10 or STEP_LOG10
        self.n_centre = len(noise)
        self.runs_per_step = self.n_centre + 2 * SEEDS_PER_SIDE * N_FREE

    def __call__(self, w):
        theta = np.asarray(to_log10(w), dtype=np.float64)
        X, seed, moved, side = design(theta, self.n_centre, SEEDS_PER_SIDE, self.step_log10)
        runs = self.simulator(X, self.noise, seed)
        terms = np.stack([runs[f'loss_{term}'] for term in TERMS], axis=1)
        slope_terms, se_terms, timing = timing_slopes(terms, runs['switch_s'], X, theta)
        slope = combine_terms(slope_terms, se_terms)
        plain, plain_se = plain_slopes(runs['loss'], X, moved, side)

        # Score with ALL runs, neighbours included. The centre alone once drew a lucky 10.8 (true value 26), and every later
        # step was sent home for failing to beat it.
        loss, loss_se = mean_and_se(runs['loss'])
        u = np.asarray(jax.nn.sigmoid(w), dtype=np.float64)
        centre = moved < 0
        runs['eeg'] = runs['eeg'][centre]                                     # traces of the current point only: disks are finite
        return dict(
            loss=loss, loss_se=loss_se, n_runs=int(np.isfinite(runs['loss']).sum()), n_planned=len(X),
            grad_w=slope * (FREE_BOUNDS[:, 1] - FREE_BOUNDS[:, 0]) * u * (1.0 - u),       # chain rule, log10 -> w
            centre={k: v[centre] if k != 'eeg' else v for k, v in runs.items()},
            details=dict(runs={**runs, 'point': X, 'seed_index': seed, 'moved': moved, 'side': side},
                         slope=slope, slope_terms=slope_terms, slope_terms_se=se_terms, timing=timing,
                         slope_total_loss=plain, slope_total_loss_se=plain_se))
