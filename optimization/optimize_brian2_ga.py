"""
Genetic algorithm on the thalamocortical propofol model, Brian2 engine: one process per simulation.

    python optimize_brian2_ga.py --openmp-threads 1

Same GA, targets and loss as the other engines. Results: results/ga_brian2_seed<seed>/ (see reporting.py).
"""
import argparse
import os
import sys

from ga_engine import HERE, add_common_arguments, evaluate_in_processes, evolve, run_simulation
from optimization_targets import DURATION_MS

FOLDER = os.path.join(HERE, '..', 'Brian2-implementation')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(p, 'brian2')
    p.add_argument('--workers', type=int, help='simulations at a time (default: CPU cores / threads per simulation)')
    p.add_argument('--openmp-threads', type=int, default=1, help='threads per simulation (default: 1)')
    args = p.parse_args()

    duration = 4000.0 if args.smoke_test else DURATION_MS
    workers = args.workers or max(1, (os.cpu_count() or 1) // args.openmp_threads)
    command = [sys.executable, 'KopellNet.py', '--openmp_threads', str(args.openmp_threads)]

    def evaluate(points, seeds):
        return evaluate_in_processes(points, seeds, lambda label, x, seed: run_simulation(command, FOLDER, label, x, duration, seed, args.seed), workers)

    evolve('brian2', evaluate, args, duration)


if __name__ == '__main__':
    main()
