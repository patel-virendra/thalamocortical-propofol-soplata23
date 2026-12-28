"""
The final exam: simulate the best point of each run, and the published model, on noise seeds no optimizer has seen.

    python check_unseen_seeds.py --gpu results/ga_jaxley_seed23 results/gd_forward_seed23

All points get the same seeds, so they can be compared pair by pair. Saves every simulation in results/unseen_seeds.npz.
"""
import argparse
import os

import numpy as np

import jaxley_simulator as jx
from forward_gradient import mean_and_se
from optimization_targets import DURATION_MS, FREE_DEFAULTS, verdict
from reporting import LINE, THIN_LINE, conductance_table, explain, feature_table, load_run

HERE = os.path.dirname(os.path.abspath(__file__))
SIMS_AT_ONCE = 96                    # fits in 6 GB of VRAM


def report(name, point, f, published_loss):
    """One point, all seeds. The mean loss hides two kinds of seeds, those that found both states and those that did not, so they
    are also shown apart."""
    f = explain(f)
    right, loss, n = verdict(f), f['loss'], len(f['loss'])
    mean, se = mean_and_se(loss)
    print(f"\n{LINE}\n{name}: loss {mean:.1f} +- {se:.1f}, median {np.nanmedian(loss):.1f}   ({100 * mean / published_loss:.0f}% of the published model's)")
    print(f"  seeds right: I {right['I'].sum()}, C {right['C'].sum()}, both {right['both'].sum()}, everything {right['everything'].sum()}, of {n}")
    for label, group in (('both states right', right['both']), ('a state missed', ~right['both'])):
        if group.any():
            print(f'  {label:<18} {group.sum():>3} seeds   mean loss {np.nanmean(loss[group]):6.1f}   {100 * np.nansum(loss[group]) / np.nansum(loss):3.0f}% of all loss')
    print(f'{THIN_LINE}\n{feature_table({k: float(np.nanmean(v)) for k, v in f.items()}, n)}\n{THIN_LINE}\n{conductance_table(point)}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='results folders')
    p.add_argument('--seeds', type=int, default=24, help='default: 24 (about 20 min for 4 points on an RTX 4050)')
    p.add_argument('--first-seed', type=int, default=9000, help='default: 9000, far away from every training seed')
    p.add_argument('--output', default=os.path.join(HERE, 'results', 'unseen_seeds.npz'))
    p.add_argument('--gpu', action='store_true', help='run on the GPU')
    args = p.parse_args()

    names, points, trained_on = ['published'], [np.asarray(FREE_DEFAULTS, float)], set()
    for folder in args.runs:
        run = load_run(folder)
        s = run['config']['settings']
        trained_on |= set(range(s['seed'], s['seed'] + s.get('seeds', 1)))
        names.append(run['config']['method'])
        points.append(run['checkpoint']['best']['params'])
    seeds = np.arange(args.first_seed, args.first_seed + args.seeds)
    if trained_on & set(seeds.tolist()):
        p.error('some of these seeds were used for training: choose another --first-seed')

    jx.use_device(args.gpu)
    env = jx.build_env(args.first_seed)
    noise, simulator = jx.noise_batch(env, DURATION_MS, seeds), jx.BatchSimulator(env, DURATION_MS)
    who, which = (a.ravel() for a in np.meshgrid(range(len(points)), range(args.seeds), indexing='ij'))
    parts = [simulator(np.array(points)[who[a:a + SIMS_AT_ONCE]], noise, which[a:a + SIMS_AT_ONCE]) for a in range(0, len(who), SIMS_AT_ONCE)]
    f = {k: np.concatenate([part[k] for part in parts]).reshape(len(points), args.seeds, *parts[0][k].shape[1:]) for k in parts[0]}

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez_compressed(args.output, names=names, points=points, seeds=seeds, **f)
    print(f'\n{args.seeds} unseen seeds ({seeds[0]} to {seeds[-1]})')
    for i, (name, point) in enumerate(zip(names, points)):
        report(name, point, {k: v[i] for k, v in f.items() if v.ndim == 2}, np.nanmean(f['loss'][0]))
    print(f'\nSaved: {args.output}')


if __name__ == '__main__':
    main()
