"""
Genetic algorithm on the thalamocortical propofol model, NEURON engine: one process per simulation.

    python optimize_neuron_ga.py --mpi-procs 2 --coreneuron

Same GA, targets and loss as the other engines. Results: results/ga_neuron_seed<seed>/ (see reporting.py).
"""
import argparse
import glob
import os
import sys

from ga_engine import HERE, add_common_arguments, evaluate_in_processes, evolve, run_simulation
from optimization_targets import DURATION_MS

FOLDER = os.path.join(HERE, '..', 'NEURON-implementation')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_arguments(p, 'neuron')
    p.add_argument('--workers', type=int, help='simulations at a time (default: CPU cores / MPI processes per simulation)')
    p.add_argument('--mpi-procs', type=int, default=1, help='MPI processes per simulation (default: 1)')
    p.add_argument('--coreneuron', action='store_true', help='use CoreNEURON (needs mechanisms compiled for it)')
    args = p.parse_args()

    duration = 4000.0 if args.smoke_test else DURATION_MS
    workers = args.workers or max(1, (os.cpu_count() or 1) // args.mpi_procs)
    command = [sys.executable, 'SoplataNet.py']
    if args.mpi_procs > 1:
        # nrniv -mpi joins the processes to one simulation. With plain python each of them would run the whole network alone
        command = ['mpiexec', '--mca', 'btl', 'self,vader', '-n', str(args.mpi_procs), '--bind-to', 'none', 'nrniv', '-mpi', '-python', 'SoplataNet.py']
    if args.coreneuron:
        if not glob.glob(os.path.join(FOLDER, '*', 'libcorenrnmech*')):
            raise SystemExit('No CoreNEURON mechanisms found. In NEURON-implementation: rm -rf x86_64 && nrnivmodl -coreneuron mod-files')
        command.append('--coreneuron')

    def evaluate(points, seeds):
        return evaluate_in_processes(points, seeds, lambda label, x, seed: run_simulation(command, FOLDER, label, x, duration, seed, args.seed), workers)

    evolve('neuron', evaluate, args, duration, coreneuron=args.coreneuron)


if __name__ == '__main__':
    main()
