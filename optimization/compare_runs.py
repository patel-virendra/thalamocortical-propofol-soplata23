"""
Side by side: any number of finished (or still running) optimizations.

    python compare_runs.py results/ga_jaxley_seed23 results/gd_forward_seed23

A run's own best loss flatters it, most of all the GA's, which was picked from thousands of tries on one noise seed.
For a fair verdict put the winners through check_unseen_seeds.py.
"""
import argparse

import numpy as np

from optimization_targets import FREE_LABELS, times_published
from reporting import load_run

SAME_BASIN = 0.20                    # log10: closer than this in every conductance (x1.6) counts as the same solution


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('runs', nargs='+', help='results folders')
    runs = [load_run(folder) for folder in p.parse_args().runs]
    best = [r['checkpoint']['best'] for r in runs]
    names = [r['config']['method'] for r in runs]

    def line(label, values):
        print(f'{label:<24}' + ''.join(f'{v:>22}' for v in values))

    line('', names)
    line('steps done', [len(r['steps']) for r in runs])
    line('simulations', [r['checkpoint']['simulations'] for r in runs])
    line('hours', [f"{sum(s['summary']['seconds'] for s in r['steps']) / 3600:.1f}" for r in runs])
    line('loss, first step', [f"{r['steps'][0]['loss']:.1f}" for r in runs])
    line('loss, best', [f"{b['loss']:.1f} (step {b['step']})" for b in best])
    print('\nConductances of the best point, x published')
    for i, label in enumerate(FREE_LABELS):
        line('  ' + label, [f"{times_published(b['params'])[i]:.2f}" for b in best])
    if len(runs) > 1:
        print(f'\nLargest difference from {names[0]} (log10)')
        for name, b in zip(names[1:], best[1:]):
            gap = np.abs(b['params'] - best[0]['params'])
            print(f"  {name:<22}{gap.max():.2f} in {FREE_LABELS[gap.argmax()]}: {'same basin' if gap.max() < SAME_BASIN else 'different solutions'}")


if __name__ == '__main__':
    main()
