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


def toy_evaluate(pop):
    n = len(pop)
    f = {k: np.ones(n) for k in reporting.LOSS_PARTS + reporting.RATES + reporting.WAVES + reporting.STATE}
    f['loss'] = 2 + 50 * ((pop - GOAL) ** 2).sum(axis=1)
    f['loss'][-1] = np.nan                                   # one simulation always crashes, as in real life
    return f


def args(folder, generations, resume=False):
    return argparse.Namespace(output=str(folder), seed=64, pop_size=32, generations=generations, resume=resume)


def test_improves_and_resumes_exactly(tmp_path):
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'a', 12), 1.0)
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'b', 5), 1.0)
    ga.evolve('toy', toy_evaluate, args(tmp_path / 'b', 12, resume=True), 1.0)
    a, b = load_run(tmp_path / 'a')['steps'], load_run(tmp_path / 'b')['steps']
    assert len(a) == len(b) == 12
    assert all(np.array_equal(x['population'], y['population']) for x, y in zip(a, b))
    best = [s['summary']['best_loss'] for s in a]
    assert best == sorted(best, reverse=True) and best[-1] < 0.3 * best[0]
    assert np.allclose(a[0]['population'][0], FREE_DEFAULTS)
    assert a[-1]['summary']['simulations'] == 12 * 32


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
    losses = rng.rand(64)
    new = ga.next_population(pop, losses, pop[7], stagnation, rng)
    assert (new >= ga.LOW).all() and (new <= ga.HIGH).all()
    assert np.array_equal(new[0], pop[7]) and np.array_equal(new[1], pop[losses.argmin()])


def simulate(command, folder, index):
    return ga.run_simulation([sys.executable, '-c', command], folder, index, FREE_DEFAULTS, 4000.0, 23)


FAKE_ENGINE = """
import pickle, sys
import numpy as np
t = np.arange(0, 4000, 5.0)
data = dict(network_params=dict(Npy=100, Ninh=20, Ntc=20, Nre=20), eeg=dict(time=t, signal=t / 5),
            spikes=dict(tVec=np.arange(0, 4000, 5.0), idVec=np.arange(800) % 160))
pickle.dump(data, open(sys.argv[sys.argv.index('--output_file') + 1], 'wb'))
"""


def test_engines_with_processes_leave_eeg_and_reasons(tmp_path):
    """One candidate works, one crashes: the EEG of the first and the last words of the second must reach the results folder."""
    commands = [FAKE_ENGINE, "raise ValueError('membrane on strike')"]
    a = argparse.Namespace(output=str(tmp_path / 'run'), seed=23, pop_size=2, generations=1, resume=False)
    ga.evolve('toy', lambda pop: ga.evaluate_in_processes(pop, lambda i, x: simulate(commands[i], str(tmp_path), i), 2), a, 4000.0)
    step = load_run(tmp_path / 'run')['steps'][0]
    assert np.array_equal(step['eeg'], np.arange(800))
    assert np.isnan(step['candidates']['loss'][1])
    assert 'candidate 1 left no output' in (log := (tmp_path / 'run' / 'run.log').read_text()) and 'membrane on strike' in log


def test_reasons_survive_when_everything_fails(tmp_path):
    a = argparse.Namespace(output=str(tmp_path / 'run'), seed=23, pop_size=2, generations=1, resume=False)
    with pytest.raises(RuntimeError, match='Every candidate failed'):
        ga.evolve('toy', lambda pop: ga.evaluate_in_processes(pop, lambda i, x: simulate("raise ValueError('strike')", str(tmp_path), i), 2), a, 4000.0)
    assert (tmp_path / 'run' / 'run.log').read_text().count('ValueError: strike') == 2


def test_code_copy_holds_the_simulators(tmp_path):
    ga.evolve('toy', toy_evaluate, args(tmp_path, 1), 1.0)
    names = zipfile.ZipFile(tmp_path / 'code.zip').namelist()
    assert {'optimization/ga_engine.py', 'NEURON-implementation/network.py', 'NEURON-implementation/mod-files/TC.mod',
            'Brian2-implementation/network.py', 'Jaxley-implementation/channels_jaxley.py'} <= set(names)
