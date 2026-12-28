"""
The genetic algorithm, shared by NEURON, Brian2 and Jaxley. Each engine only has to answer one question:
"here are 48 candidates, how bad are they?"

One noise seed for all candidates and generations. GD cannot live with that (a single seed gives it one lucky or unlucky
landscape), but a population can: 48 candidates per generation average out the luck that a single gradient has to swallow.
The winner still has to prove itself on seeds it has never seen.
"""
import os
import time

import numpy as np

from optimization_targets import DEFAULT_SEED, FREE_BOUNDS, FREE_DEFAULTS, TARGET_LOSS, verdict
from reporting import LINE, THIN_LINE, RunFolder, conductance_table, count_right, explain, feature_table, summary_columns

HERE = os.path.dirname(os.path.abspath(__file__))
LOW, HIGH = FREE_BOUNDS[:, 0].astype(float), FREE_BOUNDS[:, 1].astype(float)
SPAN = HIGH - LOW
N_FREE = len(SPAN)

INIT_SIGMA = 0.20                    # all sigmas are fractions of a conductance's allowed range
ELITE = 0.15                         # survive unchanged
POLISH, POLISH_SIGMA, POLISH_P = 0.20, 0.03, 0.60          # small steps around the elite
TOURNAMENT = 3
BLX_ALPHA, CROSSOVER_P = 0.30, 0.80  # children may land 30% beyond their parents, as children do
MUTATION_P = 0.50
MUTATION_SIGMA = {'normal': 0.12, 'stagnating': 0.18, 'stuck': 0.24}
STAGNATING_AFTER, STUCK_AFTER = 4, 8 # generations without a new best
RESET_FRACTION = 0.15                # when stuck, this share of the population starts over at random
PATIENCE, MIN_GENERATIONS = 12, 24   # stop if 12 generations bring less than 1% (checked from gen 24)


def mood(stagnation):
    return 'stuck' if stagnation >= STUCK_AFTER else 'stagnating' if stagnation >= STAGNATING_AFTER else 'normal'


def first_population(size, rng):
    """Candidate 0 is the published model, the rest are scattered around it."""
    pop = np.tile(FREE_DEFAULTS.astype(float), (size, 1))
    pop[1:] += rng.normal(0, INIT_SIGMA * SPAN, (size - 1, N_FREE))
    return np.clip(pop, LOW, HIGH)


def next_population(pop, losses, best_ever, stagnation, rng):
    """Elite, polished elite, then children of tournament winners."""
    size, state = len(pop), mood(stagnation)
    n_elite = max(2, int(ELITE * size))
    n_polish = max(1, int(POLISH * size))
    new = np.zeros_like(pop)
    new[0] = best_ever
    new[1:n_elite] = pop[np.argsort(losses)[:n_elite - 1]]

    for i in range(n_elite, min(size, n_elite + n_polish)):
        new[i] = new[i % n_elite]
        for p in range(N_FREE):
            if rng.rand() < POLISH_P:
                new[i, p] += rng.normal(0, POLISH_SIGMA * SPAN[p])

    def winner():
        entrants = rng.choice(size, size=TOURNAMENT, replace=False)
        return pop[entrants[np.argmin(losses[entrants])]]

    for i in range(min(size, n_elite + n_polish), size):
        if state == 'stuck' and i >= int((1 - RESET_FRACTION) * size):
            new[i] = [rng.uniform(lo, hi) for lo, hi in zip(LOW, HIGH)]
            continue
        mum, dad = winner(), winner()
        for p in range(N_FREE):
            if rng.rand() < CROSSOVER_P:
                mix = rng.uniform(-BLX_ALPHA, 1 + BLX_ALPHA)
                new[i, p] = mix * mum[p] + (1 - mix) * dad[p]
            else:
                new[i, p] = mum[p] if rng.rand() < 0.5 else dad[p]
            if rng.rand() < MUTATION_P:
                new[i, p] += rng.normal(0, MUTATION_SIGMA[state] * SPAN[p])
    return np.clip(new, LOW, HIGH)


def add_common_arguments(parser, engine):
    parser.add_argument('--generations', type=int, default=24, help='default: 24')
    parser.add_argument('--pop-size', type=int, default=48, help='default: 48')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'noise seed of every simulation, and of the GA itself (default: {DEFAULT_SEED})')
    parser.add_argument('--output', help=f'results folder (default: results/ga_{engine}_seed<seed>)')
    parser.add_argument('--resume', action='store_true', help='continue the run in the results folder')
    parser.add_argument('--smoke-test', action='store_true', help='short simulations: checks the plumbing, not the neuroscience')


def evolve(engine, evaluate, args, duration_ms, **settings):
    """evaluate(population (N, 5) in log10) -> dict of arrays, one value per candidate: 'loss' (nan = failed) and all features,
    plus an optional list 'failures': what went wrong, for run.log."""
    run = RunFolder(args.output or os.path.join(HERE, 'results', f'ga_{engine}_seed{args.seed}'), f'ga_{engine}', dict(
        engine=engine, seed=args.seed, pop_size=args.pop_size, duration_ms=duration_ms, elite=ELITE, polish=(POLISH, POLISH_SIGMA, POLISH_P),
        tournament=TOURNAMENT, crossover=(BLX_ALPHA, CROSSOVER_P), mutation=(MUTATION_P, MUTATION_SIGMA), init_sigma=INIT_SIGMA, **settings), args.resume)
    rng = np.random.RandomState(args.seed)
    pop, best, stagnation, simulations = first_population(args.pop_size, rng), None, 0, 0
    run.say(f'Genetic algorithm, {engine}: {args.generations} generations of {args.pop_size} candidates, {duration_ms / 1000:g} s each, noise seed {args.seed}')
    if run.checkpoint:
        c = run.checkpoint
        pop, best, stagnation, simulations = c['population'], c['best'], c['stagnation'], c['simulations']
        rng.set_state(c['rng'])
        run.say(f'Resuming after generation {len(run.steps)}.')

    status = 'All generations done'
    for gen in range(len(run.steps) + 1, args.generations + 1):
        t0 = time.time()
        f = evaluate(pop)
        for message in f.pop('failures', []):
            run.say(message)
        losses = np.where(np.isfinite(f['loss']), f['loss'], np.inf)
        simulations += len(pop)
        ok = np.isfinite(losses)
        if not ok.any():
            raise RuntimeError('Every candidate failed. Run one simulation by hand: the messages above say what the engine disliked.')
        i = int(np.argmin(losses))
        f = explain(f)
        champion = {k: float(v[i]) for k, v in f.items() if np.ndim(v) == 1}
        if best is None or losses[i] < best['loss'] - 1e-4:
            best, stagnation, note = dict(loss=float(losses[i]), step=gen, params=pop[i].copy(), features=champion), 0, 'new best'
        else:
            stagnation, note = stagnation + 1, f'no new best for {stagnation + 1}'

        children = next_population(pop, losses, best['params'], stagnation, rng)
        right, seconds, mean_loss = count_right(f), time.time() - t0, float(losses[ok].mean())
        run.say(f"\n{LINE}\n[{gen}/{args.generations}]  loss {losses[i]:.1f}   population mean {mean_loss:.1f}   best {best['loss']:.1f} (step {best['step']})   {seconds / 60:.1f} min")
        run.say(f'  {note}; the table shows the best candidate of this generation\n{THIN_LINE}\n{feature_table(champion)}')
        run.say(f"  candidates right: I {right['I']}, C {right['C']}, both {right['both']}, everything {right['everything']}, of {len(pop)}"
                + (f'   ({(~ok).sum()} failed)' if not ok.all() else '') + (f'   {mood(stagnation)}: mutating harder' if mood(stagnation) != 'normal' else ''))
        run.say(f'{THIN_LINE}\n{conductance_table(pop[i])}')
        run.save(dict(
            step=gen, params=pop[i].copy(), loss=float(losses[i]), note=note, population=pop.copy(), best_index=i, stagnation=stagnation,
            candidates={k: v for k, v in f.items() if k != 'eeg'}, right=verdict(f), eeg=np.asarray(f['eeg'][i]) if 'eeg' in f else None,
            summary=summary_columns(gen, losses[i], best['loss'], pop[i], champion, right, len(pop), simulations, seconds,
                                    mean_loss=mean_loss, stagnation=stagnation),
        ), dict(population=children, best=best, stagnation=stagnation, simulations=simulations, rng=rng.get_state()))
        pop = children

        if best['loss'] <= TARGET_LOSS:
            status = f'Target loss {TARGET_LOSS} reached'
            break
        if gen >= MIN_GENERATIONS and run.steps[-PATIENCE]['loss'] - losses[i] < 0.01 * abs(run.steps[-PATIENCE]['loss']):
            status = f'Stopped: less than 1% better in {PATIENCE} generations'
            break
    if best:
        run.finish(status, best['step'], best['params'], best['loss'], best['features'])


def evaluate_in_processes(pop, simulate, workers):
    """For engines that run one simulation per process. simulate(index, free_log10) -> features, or the reason (text) if it failed."""
    from concurrent.futures import ThreadPoolExecutor        # threads only wait for subprocesses, so they are all we need
    with ThreadPoolExecutor(workers) as pool:
        results = list(pool.map(simulate, range(len(pop)), pop))
    failures = [r for r in results if isinstance(r, str)]
    template = next((r for r in results if not isinstance(r, str)), {'loss': np.nan})
    f = {k: np.array([np.full(np.shape(v), np.nan) if isinstance(r, str) else r[k] for r in results]) for k, v in template.items()}
    return dict(f, failures=failures)


def run_simulation(command, folder, index, free_log10, duration_ms, seed, timeout_s=3600):
    """Runs one NEURON or Brian2 simulation as a subprocess and returns its features and EEG, or the reason (text) if it failed."""
    import pickle
    import subprocess
    import tempfile
    from features_numpy import loss_and_features
    from optimization_targets import CHUNK_MS, FREE_NAMES

    with tempfile.TemporaryDirectory(prefix='ga_') as tmp:
        output = os.path.join(tmp, 'sim.pkl')
        conductances = [a for name, x in zip(FREE_NAMES, free_log10) for a in (f'--{name}', f'{10.0 ** x:.8e}')]
        try:
            done = subprocess.run([*command, '--record_eeg', '--no_plots', '--duration', f'{duration_ms:.1f}', '--output_file', output,
                                   '--seed', str(seed), *conductances],
                                  cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return f'  candidate {index}: gave up after {timeout_s} s'
        if not os.path.exists(output):
            return f'  candidate {index} left no output. Its last words:\n' + '\n'.join(done.stderr.strip().split('\n')[-6:])
        with open(output, 'rb') as f:
            data = pickle.load(f)
    sizes = [data['network_params'][name] for name in ('Npy', 'Ninh', 'Ntc', 'Nre')]
    eeg = data['eeg']
    if len(eeg['signal']) != round(duration_ms / CHUNK_MS):
        return f"  candidate {index}: {len(eeg['signal'])} EEG samples instead of one per {CHUNK_MS:g} ms"
    _, features = loss_and_features(data['spikes']['tVec'], data['spikes']['idVec'], eeg['time'], eeg['signal'], sizes, duration_ms)
    return dict(features, eeg=eeg['signal'])
