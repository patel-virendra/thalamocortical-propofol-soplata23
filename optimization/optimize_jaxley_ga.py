"""
Genetic algorithm on the thalamocortical propofol model, Jaxley engine: the whole population in one GPU batch.

    python optimize_jaxley_ga.py --gpu

Same simulator, noise and loss as optimize_jaxley_gd.py. Results: results/ga_jaxley_seed<seed>/ (see reporting.py).
"""
import argparse

import jaxley_simulator as jx
from ga_engine import add_common_arguments, evolve, seed_pool
from optimization_targets import DURATION_MS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(p, 'jaxley')
    p.add_argument('--gpu', action='store_true', help='run on the GPU')
    args = p.parse_args()

    jx.use_device(args.gpu)
    duration = 4000.0 if args.smoke_test else DURATION_MS
    env = jx.build_env(args.seed, small=args.smoke_test)
    noise = jx.noise_batch(env, duration, seed_pool(args))
    simulator = jx.BatchSimulator(env, duration)
    evolve('jaxley', lambda points, seeds: simulator(points, noise, seeds - args.seed), args, duration)


if __name__ == '__main__':
    main()
