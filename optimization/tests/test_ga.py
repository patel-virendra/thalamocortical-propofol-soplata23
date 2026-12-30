"""The GA on a problem that takes microseconds instead of minutes."""
import argparse
import sys
import zipfile

import numpy as np
import pytest

import ga_engine as ga
import reporting
from optimization_targets import FREE_DEFAULTS
from reporting import load_run

GOAL = FREE_DEFAULTS + np.array([-0.6, 0.1, -0.3, 0.5, -0.1])


def toy_evaluate(pop, seeds):
    n = len(pop)
    f = {k: np.ones(n) for k in reporting.LOSS_PARTS + reporting.RATES + reporting.WAVES + reporting.STATE}
    f['loss'] = 2 + 50 * ((pop - GOAL) ** 2).sum(axis=1)
    f['loss'][-1] = np.nan                                   # one simulation always crashes, as in real life
    return f


def args(folder, generations, resume=False, seed=64, pop_size=32, seeds=2, start='published'):
    return argparse.Namespace(output=str(folder), seed=seed, pop_size=pop_size, seeds=seeds, generations=generations, resume=resume, start=start)


def test_improves_and_resumes_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, 'FINAL_EXAM', False)               # plain generations only
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'a', 12), 1.0)
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'b', 5), 1.0)
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'b', 12, resume=True), 1.0)
    a, b = load_run(tmp_path / 'a')['steps'], load_run(tmp_path / 'b')['steps']
    assert len(a) == len(b) == 12
    assert all(np.array_equal(x['population'], y['population']) for x, y in zip(a, b))
    best = [s['summary']['best_loss'] for s in a]
    assert best == sorted(best, reverse=True) and best[-1] < 0.3 * best[0]
    assert np.allclose(a[0]['population'][0], FREE_DEFAULTS)
    assert a[-1]['summary']['simulations'] == 12 * 32 * 2


def test_never_overwrites_or_mixes_runs(tmp_path):
    ga.evolve('toy', toy_evaluate, args(tmp_path, 2), 1.0)
    with pytest.raises(SystemExit, match='already holds'):
        ga.evolve('toy', toy_evaluate, args(tmp_path, 3), 1.0)
    with pytest.raises(SystemExit, match='Cannot resume'):
        ga.evolve('toy', toy_evaluate, args(tmp_path, 3, resume=True), 2.0)


def test_never_resumes_with_another_loss(tmp_path, monkeypatch):
    ga.evolve('toy', toy_evaluate, args(tmp_path, 2), 1.0)
    monkeypatch.setattr(reporting.targets, 'SWITCH_WEIGHT', 7.0)
    with pytest.raises(SystemExit, match='have changed'):
        ga.evolve('toy', toy_evaluate, args(tmp_path, 3, resume=True), 1.0)


@pytest.mark.parametrize('stagnation', [0, 5, 9])
def test_children_stay_in_bounds_and_the_best_survives(stagnation):
    rng = np.random.RandomState(0)
    pop = ga.first_population(64, rng)
    new = ga.next_population(pop, rng.rand(64), pop[[7, 3]], stagnation, rng)
    assert (new >= ga.LOW).all() and (new <= ga.HIGH).all()
    assert np.array_equal(new[:2], pop[[7, 3]])


def test_costs_as_much_as_gradient_descent():
    import optimize_jaxley_gd as gd
    from forward_gradient import N_FREE, SEEDS_PER_SIDE
    p = argparse.ArgumentParser()
    ga.add_common_arguments(p, 'toy')
    a, gd_seeds = p.parse_args([]), gd.DEFAULTS['forward']['seeds']
    assert a.generations == gd.STEPS
    assert a.pop_size * a.seeds == gd_seeds + 2 * SEEDS_PER_SIDE * N_FREE == 48
    assert ga.seed_pool(a) == list(range(a.seed, a.seed + gd_seeds))


def test_seeds_take_turns_and_the_elite_collects_them(tmp_path, monkeypatch):
    monkeypatch.setattr(ga, 'FINAL_EXAM', False)               # plain generations only
    seen = []
    ga.evolve('toy', lambda x, s: seen.append((x, s)) or toy_evaluate(x, s), args(tmp_path, 6), 1.0)
    steps = load_run(tmp_path)['steps']
    assert [s['noise_seeds'] for s in steps] == [[a, a + 1] for a in (64, 66, 68, 70, 64, 66)]
    x, s = seen[0]
    assert np.array_equal(s[:4], [64, 65] * 2) and np.array_equal(x[0], x[1]) and not np.array_equal(x[1], x[2])
    assert (steps[1]['candidates']['n_seeds'][:4] == 4).all() and (steps[1]['candidates']['n_seeds'][5:] == 2).all()


def test_a_lucky_candidate_loses_its_crown(tmp_path, monkeypatch):
    """The point that scores best on the first two seeds is terrible on the next two. The solid one must win."""
    monkeypatch.setattr(ga, 'FINAL_EXAM', False)               # plain generations only
    def evaluate(x, seeds):
        f = {k: np.ones(len(x)) for k in reporting.LOSS_PARTS + reporting.RATES + reporting.WAVES + reporting.STATE}
        f['loss'] = np.full(len(x), 60.0) + seeds % 2
        for point, loss in ((lucky, np.where(seeds < 66, 1.0, 90.0)), (solid, np.full(len(x), 10.0))):
            f['loss'] = np.where((x == point).all(axis=1), loss, f['loss'])
        return f
    lucky, solid = ga.first_population(32, np.random.RandomState(64))[[5, 9]]
    ga.evolve('toy', evaluate, args(tmp_path, 3), 1.0)
    steps = load_run(tmp_path)['steps']
    assert np.array_equal(steps[0]['params'], lucky) and np.array_equal(steps[1]['params'], solid)
    assert steps[2]['loss'] == pytest.approx(10) and steps[2]['summary']['runs'] == 6


def test_candidate_needs_half_of_its_seeds():
    c = ga.Candidate(FREE_DEFAULTS, 1)
    for seed, loss in enumerate([3.0, np.nan, 5.0, np.nan]):
        c.add(seed, dict(loss=loss))
    assert c.loss == 4
    c.add(4, dict(loss=np.nan))
    assert c.loss == np.inf
    c.add(4, dict(loss=1.0))                                 # the same seed again, and this time it works
    assert c.loss == 3


def processes(commands, folder):
    """An evaluate() whose first candidate runs the first command, and so on."""
    simulate = lambda label, x, seed: ga.run_simulation([sys.executable, '-c', commands[int(label.split()[1][:-1])]], folder, label, x, 4000.0, seed, 23)
    return lambda points, seeds: ga.evaluate_in_processes(points, seeds, simulate, 4)


FAKE_ENGINE = """
import pickle, sys
import numpy as np
assert sys.argv[sys.argv.index('--network_seed') + 1] == '23' and sys.argv[sys.argv.index('--seed') + 1] in ('23', '24')
t = np.arange(0, 4000, 5.0)
data = dict(network_params=dict(Npy=100, Ninh=20, Ntc=20, Nre=20), eeg=dict(time=t, signal=t / 5),
            spikes=dict(tVec=np.arange(0, 4000, 5.0), idVec=np.arange(800) % 160))
pickle.dump(data, open(sys.argv[sys.argv.index('--output_file') + 1], 'wb'))
"""


def test_engines_with_processes_leave_eeg_and_reasons(tmp_path):
    """One candidate works, one crashes: the EEG of the first and the last words of the second must reach the results folder."""
    commands = [FAKE_ENGINE, "raise ValueError('membrane on strike')"]
    ga.evolve('toy', processes(commands, str(tmp_path)), args(tmp_path / 'run', 1, seed=23, pop_size=2, seeds=2), 4000.0)
    step = load_run(tmp_path / 'run')['steps'][0]
    assert np.array_equal(step['eeg'], [np.arange(800)] * 2)
    assert np.isnan(step['candidates']['loss'][1])
    assert 'candidate 1, seed 24 left no output' in (log := (tmp_path / 'run' / 'run.log').read_text()) and 'membrane on strike' in log


def test_reasons_survive_when_everything_fails(tmp_path):
    with pytest.raises(RuntimeError, match='Every simulation failed'):
        ga.evolve('toy', processes(["raise ValueError('strike')"] * 2, str(tmp_path)), args(tmp_path / 'run', 1, seed=23, pop_size=2, seeds=1), 4000.0)
    assert (tmp_path / 'run' / 'run.log').read_text().count('ValueError: strike') == 2


def test_code_copy_holds_the_simulators(tmp_path):
    ga.evolve('toy', toy_evaluate, args(tmp_path, 1), 1.0)
    names = zipfile.ZipFile(tmp_path / 'code.zip').namelist()
    assert {'optimization/ga_engine.py', 'NEURON-implementation/network.py', 'NEURON-implementation/mod-files/TC.mod',
            'Brian2-implementation/network.py', 'Jaxley-implementation/channels_jaxley.py'} <= set(names)


def test_final_exam_costs_the_same_and_resumes_exactly(tmp_path, monkeypatch):
    assert ga.FINAL_EXAM
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'a', 8, pop_size=24), 1.0)
    real_run, calls = ga.explain, []

    def interrupted(f):
        calls.append(1)
        if len(calls) == 6:
            raise KeyboardInterrupt
        return real_run(f)
    monkeypatch.setattr(ga, 'explain', interrupted)
    with pytest.raises(KeyboardInterrupt):
        ga.evolve('toy', toy_evaluate, args(tmp_path / 'b', 8, pop_size=24), 1.0)
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'b', 8, pop_size=24, resume=True), 1.0)
    a, b = load_run(tmp_path / 'a')['steps'], load_run(tmp_path / 'b')['steps']
    assert len(a) == len(b) == 8 and all(np.array_equal(x['population'], y['population']) for x, y in zip(a, b))
    exam = a[-1]
    assert exam['population'].shape == (6, 5) and exam['noise_seeds'] == list(range(64, 72))
    assert exam['summary']['simulations'] == 8 * 48 and (exam['candidates']['n_seeds'] == 8).all()
    tried = {x.tobytes() for s in a[:-1] for x in s['population']}
    assert all(x.tobytes() in tried for x in exam['population'])                    # nobody new sits the exam
    with pytest.raises(SystemExit, match='final exam'):
        ga.evolve('toy', toy_evaluate, args(tmp_path / 'a', 9, pop_size=24, resume=True), 1.0)


def test_random_start_knows_nothing_of_the_published_values(tmp_path):
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'a', 12, start='random'), 1.0)
    steps = load_run(tmp_path / 'a')['steps']
    u = (steps[0]['population'] - ga.LOW) / ga.SPAN
    assert (u >= 0.1).all() and (u <= 0.9).all() and u.std(axis=0).min() > 0.15
    assert not (np.abs(steps[0]['population'] - FREE_DEFAULTS).max(axis=1) < 1e-6).any()
    assert steps[-1]['summary']['best_loss'] < 0.5 * steps[0]['summary']['best_loss']
    with pytest.raises(SystemExit, match='Cannot resume'):
        ga.evolve('toy', toy_evaluate, args(tmp_path / 'a', 13, resume=True), 1.0)
