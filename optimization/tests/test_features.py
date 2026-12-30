"""The two loss implementations must agree with each other, with SciPy, and with arithmetic."""
import numpy as np
import jax.numpy as jnp
import pytest
from scipy.signal import butter, sosfiltfilt

import features_jaxley as fj
import features_numpy as fn
import optimization_targets as ot
import reporting

DURATION, SIZES = ot.DURATION_MS, ot.POP_SIZES


def fake_brain(switch_ms=10500.0, seed=0, fast_I=25.0):
    """Spikes at exactly the target rates, slow waves of 300/75 mV and fast waves of 25/60 mV. The perfect patient."""
    rng = np.random.default_rng(seed)
    times, ids, first = [], [], 0
    for pop, n in zip(ot.POPULATIONS, SIZES):
        for cell in range(first, first + n):
            for state, start, end in (('I', 0.0, switch_ms), ('C', switch_ms, DURATION)):
                rate = ot.TARGET_RATES[f'{pop}_{state}']
                if pop == 'TC' and state == 'I':                          # synchronous bursts with 1 s gaps: that is what I looks like
                    spikes = np.arange(start + 500.0, end, 1000.0 / rate * 3).repeat(3) + np.tile([0.0, 5.0, 10.0], len(np.arange(start + 500.0, end, 3000.0 / rate)))
                else:
                    spikes = np.arange(start + rng.uniform(0, 1000.0 / rate), end, 1000.0 / rate)
                times.append(spikes[spikes < end])
                ids.append(np.full((spikes < end).sum(), cell))
        first += n
    t = np.arange(0.0, DURATION, ot.CHUNK_MS)
    in_C = t >= switch_ms
    eeg = np.sqrt(2) * (np.where(in_C, 75.0, 300.0) * np.sin(2 * np.pi * 0.5 * t / 1000) + np.where(in_C, 60.0, fast_I) * np.sin(2 * np.pi * 12 * t / 1000))
    return np.concatenate(times), np.concatenate(ids), t, eeg


def both_losses(brain):
    times, ids, t, eeg = brain
    pop = np.searchsorted(np.cumsum(SIZES), ids, side='right')
    counts = np.zeros((len(t), 4), np.float32)
    np.add.at(counts, ((times / ot.CHUNK_MS).astype(int), pop), 1)
    return fn.loss_and_features(times, ids, t, eeg, SIZES, DURATION), fj.make_loss_fn(DURATION)(jnp.asarray(eeg, jnp.float32), jnp.asarray(counts), jnp.asarray(counts[:, 2]))


@pytest.mark.parametrize('switch_ms', [4500.0, 10500.0, 22000.0])
def test_numpy_and_jax_agree(switch_ms):
    (a, fa), (b, fb) = both_losses(fake_brain(switch_ms))
    # Exact spike times and 5 ms bins may place the switch one detector step (0.2 s) apart
    one_step = 0.21
    assert float(b) == pytest.approx(a, rel=0.01, abs=one_step)
    for key in fa:
        if np.ndim(fa[key]) == 0:
            assert float(fb[key]) == pytest.approx(fa[key], rel=0.01, abs=one_step if 'switch' in key or key == 'loss' else 0.06), key


def test_perfect_patient_passes_and_late_switch_costs():
    (good, f), _ = both_losses(fake_brain())
    assert good < 1.5 and ot.verdict(f)['everything'] and 6 <= f['switch_s'] <= 21
    (late, g), _ = both_losses(fake_brain(23000.0))
    assert g['loss_switch'] == pytest.approx(g['switch_s'] - 21.0) and late > good


def test_loss_is_the_sum_of_its_parts():
    for _, f in both_losses(fake_brain(7000.0)):
        assert float(f['loss']) == pytest.approx(sum(float(f[k]) for k in ('loss_rate', 'loss_slow', 'loss_fast', 'loss_switch')), rel=1e-5)


@pytest.mark.parametrize('switch_ms', [4500.0, 10500.0, 22000.0])
def test_feature_table_accounts_for_the_whole_loss(switch_ms):
    for _, f in both_losses(fake_brain(switch_ms)):
        g = reporting.explain({k: np.asarray(v, float) for k, v in f.items() if np.ndim(v) == 0})
        assert sum(g[k] for k in reporting.TERM_LOSSES) == pytest.approx(float(f['loss']), rel=1e-4)
        text = reporting.feature_table(g)
        assert len(text.split('\n')) == 1 + 3 + len(reporting.TERMS) + 1 and 'nan' not in text


def test_fast_wave_in_I_counts():
    (good, _), _ = both_losses(fake_brain())
    for size, off in ((60.0, 0.5), (10.0, 0.5)):                            # 50% above 40 mV, half of 20 mV
        for loss, f in both_losses(fake_brain(fast_I=size)):
            g = reporting.explain({k: np.asarray(v, float) for k, v in f.items() if np.ndim(v) == 0})
            assert float(loss) > good + 0.5 and g['off_fast_I'] == pytest.approx(off, abs=0.03) and not g['ok_fast_I']
            assert not ot.verdict(f)['everything'] and ot.verdict(f)['both']


@pytest.mark.parametrize('band', [ot.SLOW_BAND_HZ, ot.FAST_BAND_HZ])
def test_jax_filter_is_sosfiltfilt(band):
    x = np.random.default_rng(1).normal(0, 100, 4000).cumsum() * 0.05
    expected = sosfiltfilt(butter(2, [f / 100 for f in band], btype='band', output='sos'), x)
    assert np.abs(np.asarray(fj.bandpass(fj.bandpass_coeffs(band), jnp.asarray(x, jnp.float32))) - expected).max() < 0.01 * expected.std() + 0.5


def test_band_violation():
    for violation in (fn.band_violation, fj.band_violation):
        assert float(violation(np.sqrt(45 * 90), (45, 90))) == pytest.approx(0, abs=1e-6)
        assert float(violation(45.0, (45, 90))) == pytest.approx(0.05, abs=1e-5)
        assert float(violation(22.5, (45, 90))) == pytest.approx(2.05, abs=1e-5)          # one octave down = two half-bands
        assert float(violation(1e-3, (45, 90))) < 9                                       # hopeless, but not infinitely so


def test_in_rate_counts_three_times():
    """The weight is in three places (both feature files and explain), and they must agree."""
    (_, f), (_, g) = both_losses(fake_brain())
    rate = lambda f: sum(ot.POPULATION_WEIGHTS[p] * (1.5 * off + off ** 2) for p in ot.POPULATIONS for s in 'IC'
                         for off in [abs(float(f[f'r_{p.lower()}_{s}']) / ot.TARGET_RATES[f'{p}_{s}'] - 1)])
    e = reporting.explain({k: np.asarray(v, float) for k, v in g.items() if np.ndim(v) == 0})
    assert ot.POPULATION_WEIGHTS['IN'] == 3 and rate(g) > 0
    assert float(f['loss_rate']) == pytest.approx(rate(f), rel=1e-4) and float(g['loss_rate']) == pytest.approx(rate(g), rel=1e-6)
    assert sum(float(e[f'loss_{p}_{s}']) for p in ot.POPULATIONS for s in 'IC') == pytest.approx(rate(g), rel=1e-6)
