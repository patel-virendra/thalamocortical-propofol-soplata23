"""
Where do the settings of gradient descent come from? From the same place as those of the GA: see tune_ga.py.

    python tune_ga.py simulate --gpu        # the real simulations, shared with the GA; nothing older is used
    python tune_gd.py ablation              # change one setting at a time, 200 GD runs per setting and case
    python tune_gd.py search                # random combinations; the finalists are compared on fresh GD runs

This runs the real optimizer (optimize_jaxley_gd.descend, forward_gradient.ForwardGradient, stage 0) on the two stand-ins, from
both starts. Only the network is replaced. Every run has the full budget of 1152 simulations, stage 0 included, and is judged by
the true loss of the point it returns: the mean of 1500 new draws.

Do not take the winner at its word. The stand-ins preferred lr 0.3 and STEP_LOG10 0.30; on the real network that run ended at a
loss of 45, against 22 with 0.1 and 0.15 (48 new noise seeds). Near the good region the stand-ins have almost no simulations
to learn from. Settings are therefore decided by real runs.
"""
import argparse
import io
import os

import tune_ga as tune                               # first: it keeps JAX off the GPU

import numpy as np

import forward_gradient as fg
import optimize_jaxley_gd as gd
from optimization_targets import DEFAULT_SEED, FREE_DEFAULTS, STEPS, verdict

BUDGET = 48 * STEPS
CHOICES = {
    'lr': [0.025, 0.05, 0.1, 0.2, 0.3, 0.5],
    'b1': [0.0, 0.5, 0.9],
    'ADAM_B2': [0.9, 0.99, 0.999],
    'rollback_se': [None, 1.0, 2.0, 3.0],            # step back when this many standard errors worse; None: never
    'MAX_SCORES': [1, 3],                            # 1: the best point is never scored again
    'WARMUP': [(), (0.25, 0.625)],
    'STEP_LOG10': [0.075, 0.15, 0.30, 0.45],
    'seeds': [(8, 4), (18, 3), (28, 2), (16, 8), (4, 2)],          # at the point, per side; the last two cost 96 and 24 per iteration
}
CURRENT = dict(gd.DEFAULTS['forward'], seeds=(gd.DEFAULTS['forward']['seeds'], fg.SEEDS_PER_SIDE),
               **{k: getattr(gd, k) for k in ('ADAM_B2', 'MAX_SCORES', 'WARMUP')}, STEP_LOG10=fg.STEP_LOG10)
CURRENT = {k: CURRENT[k] for k in CHOICES}


class Silent(tune.Silent):
    def path(self, _):
        return io.BytesIO()                          # stage 0 saves its points; nobody will read them


def one_job(job):
    """One GD run on one stand-in -> true loss, reported loss, share of draws with both states right, share with everything right."""
    settings, name, start, seed = job
    points, f = tune.DATA
    i = np.random.default_rng([seed, 1]).integers(0, len(points), len(points))        # same resamples as the GA's test
    if name == 'neighbours':
        i = np.unique(i)
    model = tune.STAND_INS[name](points[i], {k: v[i] for k, v in f.items()}, np.random.default_rng([seed, 2]))
    n_centre, fg.SEEDS_PER_SIDE = settings['seeds']
    fg.STEP_LOG10 = settings['STEP_LOG10']
    gd.MAX_SCORES, gd.WARMUP = settings['MAX_SCORES'], settings['WARMUP']
    gd.Adam.__init__.__defaults__ = (settings['ADAM_B2'], 5)

    def simulator(x, noise, index):
        return {**model(x), 'eeg': np.zeros((len(x), 0))}
    run, noise = Silent(), np.zeros((n_centre, 1))
    gradient = fg.ForwardGradient(simulator, noise)
    first, spent = FREE_DEFAULTS, 0
    if start == 'random':
        first, spent = gd.stage_zero(run, simulator, np.zeros((8, 1)), seed), gd.STAGE0_RUNS
    gd.descend(run, gradient, (BUDGET - spent) // gradient.runs_per_step, settings['lr'], settings['b1'], settings['rollback_se'], first, spent)
    best = run.checkpoint['best']
    model.rng = np.random.default_rng([seed, 3])
    out = model(np.tile(best['params'], (1500, 1)))
    right = verdict(out)
    return out['loss'].mean(), best['loss'], right['both'].mean(), right['everything'].mean()


@tune.with_workers
def ablation(pool, args):
    settings = [CURRENT] + [{**CURRENT, k: v} for k, values in CHOICES.items() for v in values if v != CURRENT[k]]
    tune.report(settings, tune.run_all(pool, settings, range(args.runs), one_job), os.path.join(args.folder, 'gd_ablation.csv'), CURRENT)


@tune.with_workers
def search(pool, args):
    """As for the GA: many combinations on a few runs, the best on more, the finalists on fresh ones."""
    rng = np.random.default_rng(DEFAULT_SEED)
    settings = [CURRENT] + [{k: v[rng.integers(len(v))] for k, v in CHOICES.items()} for _ in range(149)]
    first = 100000
    for keep, runs in ((15, args.runs // 5), (3, args.runs)):
        r = tune.run_all(pool, settings, range(first, first + runs), one_job)[:, :, :, 0].mean(axis=2)
        first += runs
        order = np.argsort((r / r[0]).mean(axis=1))
        settings = [CURRENT] + [settings[i] for i in order if i != 0][:keep]
        print(f'{len(order)} combinations on {runs} GD runs each: the best {keep} go on', flush=True)
    tune.report(settings, tune.run_all(pool, settings, range(first, first + 2 * args.runs), one_job), os.path.join(args.folder, 'gd_search.csv'), CURRENT)
    for i, s in enumerate(settings[1:], 1):
        print(f'finalist {i}: {s}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['ablation', 'search'])
    p.add_argument('--folder', default=tune.FOLDER)
    p.add_argument('--runs', type=int, default=200, help='GD runs per setting and case (default: 200)')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4), help='processes (default: all cores but 4)')
    args = p.parse_args()
    {'ablation': ablation, 'search': search}[args.command](args)


if __name__ == '__main__':
    main()
