"""
The genetic algorithm, shared by NEURON, Brian2 and Jaxley. Each engine only has to answer one question:
"here are 48 simulations, how bad are they?"

Budget and data match gradient descent: 24 candidates x 2 noise seeds = 48 simulations per generation, 24 generations, and
the same 8 seeds. All candidates of a generation share 2 seeds; the next generation gets the next 2. Whoever survives is
scored on new seeds every time and is judged by the average of them all, on the full 8 after four generations.

It used to be one seed for everything. The winner scored 1.04 on that seed and 29 on sixteen: with 288 tickets, somebody
wins the lottery.
"""
import os
import time

import numpy as np

from optimization_targets import DEFAULT_SEED, FREE_BOUNDS, FREE_DEFAULTS, STARTS, STEPS, TARGET_LOSS, random_points, verdict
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
SEED_POOL = 8                        # as many as gradient descent uses
RANK_SE = 1.0                        # candidates are ranked by mean loss + this many standard errors
FINAL_EXAM = True                    # last generation: no children, the best candidates of the whole run on all seeds instead


def mood(stagnation):
    return 'stuck' if stagnation >= STUCK_AFTER else 'stagnating' if stagnation >= STAGNATING_AFTER else 'normal'


def first_population(size, rng, start='published'):
    """published: candidate 0 is the published model, the rest are scattered around it. random: anywhere."""
    if start == 'random':
        return random_points(size, rng)
    pop = np.tile(FREE_DEFAULTS.astype(float), (size, 1))
    pop[1:] += rng.normal(0, INIT_SIGMA * SPAN, (size - 1, N_FREE))
    return np.clip(pop, LOW, HIGH)


def n_elite(size):
    return max(2, int(ELITE * size))


def next_population(pop, losses, elite, stagnation, rng):
    """The elite as it is, polished copies of it, then children of tournament winners."""
    size, state, n_keep = len(pop), mood(stagnation), len(elite)
    n_polish = max(1, int(POLISH * size))
    new = np.zeros_like(pop)
    new[:n_keep] = elite

    for i in range(n_keep, min(size, n_keep + n_polish)):
        new[i] = new[i % n_keep]
        for p in range(N_FREE):
            if rng.rand() < POLISH_P:
                new[i, p] += rng.normal(0, POLISH_SIGMA * SPAN[p])

    def winner():
        entrants = rng.choice(size, size=TOURNAMENT, replace=False)
        return pop[entrants[np.argmin(losses[entrants])]]

    for i in range(min(size, n_keep + n_polish), size):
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


class Candidate:
    """One point and every simulation it has had: {seed: [features of each run]}."""

    def __init__(self, params, step):
        self.params, self.step, self.runs = params.copy(), step, {}

    def add(self, seed, features):
        self.runs.setdefault(seed, []).append(features)

    def seed_values(self, key):
        """One value per seed: the mean of its runs that worked, nan if none did."""
        means = [[r[key] for r in runs if np.isfinite(r['loss'])] for runs in self.runs.values()]
        return np.array([np.mean(v) if v else np.nan for v in means])

    @property
    def loss(self):
        """Mean over the seeds. Half of them must have worked, or a point could be saved by its one lucky survivor."""
        losses = self.seed_values('loss')
        ok = np.isfinite(losses)
        return float(losses[ok].mean()) if 2 * ok.sum() >= len(ok) > 0 else np.inf

    def loss_se(self, spread):
        return spread / np.sqrt(max(1, np.isfinite(self.seed_values('loss')).sum()))

    def features(self):
        """{feature: one value per seed}, in the order the seeds were first used."""
        return {k: self.seed_values(k) for k in next(iter(self.runs.values()))[0]}


def seed_spread(candidates):
    """Typical SD of the loss between the seeds of one candidate. Pooled: two seeds say little about their own spread."""
    variances = [np.nanvar(v, ddof=1) for v in (c.seed_values('loss') for c in candidates) if np.isfinite(v).sum() > 1]
    return float(np.sqrt(np.mean(variances))) if variances else 0.0


def add_common_arguments(parser, engine):
    parser.add_argument('--generations', type=int, default=STEPS, help=f'default: {STEPS}, as many as gradient descent has iterations')
    parser.add_argument('--pop-size', type=int, default=24, help='default: 24')
    parser.add_argument('--seeds', type=int, default=2, help=f'noise seeds per candidate and generation, taken in turn from a pool of {SEED_POOL} (default: 2)')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'first noise seed of the pool, and seed of the network and of the GA itself (default: {DEFAULT_SEED})')
    parser.add_argument('--start', choices=STARTS, default='published', help='first population: scattered around the published values, or completely random (default: published)')
    parser.add_argument('--output', help=f'results folder (default: results/ga_{engine}[_random]_seed<seed>)')
    parser.add_argument('--resume', action='store_true', help='continue the run in the results folder')
    parser.add_argument('--smoke-test', action='store_true', help='short simulations: checks the plumbing, not the neuroscience')


def seed_pool(args):
    """All noise seeds of a run: a whole number of turns, so 8 unless --seeds does not divide it."""
    return list(range(args.seed, args.seed + args.seeds * max(1, SEED_POOL // args.seeds)))


def evolve(engine, evaluate, args, duration_ms, **settings):
    """evaluate(points (N, 5) in log10, seeds (N,)) -> dict of arrays, one value per simulation: 'loss' (nan = failed) and all
    features, plus an optional list 'failures': what went wrong, for run.log."""
    pool, K, random = seed_pool(args), args.seeds, '_random' if args.start == 'random' else ''
    run = RunFolder(args.output or os.path.join(HERE, 'results', f'ga_{engine}{random}_seed{args.seed}'), f'ga_{engine}', dict(
        engine=engine, start=args.start, seed=args.seed, seeds=len(pool), seeds_per_candidate=K, pop_size=args.pop_size, duration_ms=duration_ms, elite=ELITE,
        polish=(POLISH, POLISH_SIGMA, POLISH_P), tournament=TOURNAMENT, crossover=(BLX_ALPHA, CROSSOVER_P), mutation=(MUTATION_P, MUTATION_SIGMA),
        init_sigma=INIT_SIGMA, rank_se=RANK_SE, final_exam=FINAL_EXAM, **settings), args.resume)
    rng = np.random.RandomState(args.seed)
    pop, known, champion, stagnation, simulations = first_population(args.pop_size, rng, args.start), [], None, 0, 0
    everyone, spread = [], 0.0                       # only filled when there is a final exam
    run.say(f'Genetic algorithm, {engine}: {args.generations} generations of {args.pop_size} candidates x {K} seeds, {duration_ms / 1000:g} s each, '
            f'noise seeds {pool[0]} to {pool[-1]}, {args.start} start')
    if run.checkpoint:
        c = run.checkpoint
        pop, known, stagnation, simulations = c['population'], c['elite'], c['stagnation'], c['simulations']
        champion = known[0]
        rng.set_state(c['rng'])
        everyone, spread = c['everyone'], c['spread']
        if c['examined'] and args.generations > len(run.steps):
            raise SystemExit('This run has had its final exam. To give the GA more generations, start a new run.')
        run.say(f'Resuming after generation {len(run.steps)}.')

    def score(candidate):
        return candidate.loss + RANK_SE * candidate.loss_se(spread)

    status = 'All generations done'
    for gen in range(len(run.steps) + 1, args.generations + 1):
        t0 = time.time()
        turn = (gen - 1) % (len(pool) // K)
        seeds = pool[turn * K:(turn + 1) * K]
        exam = FINAL_EXAM and gen == args.generations and gen > 1
        if exam:                                     # same number of simulations: 6 finalists x 8 seeds instead of 24 x 2
            everyone.sort(key=score)
            known, seeds, K = everyone[:max(1, len(pop) * K // len(pool))], pool, len(pool)
            pop = np.array([c.params for c in known])
        f = evaluate(np.repeat(pop, K, axis=0), np.tile(seeds, len(pop)))
        for message in f.pop('failures', []):
            run.say(message)
        eeg = f.pop('eeg', None)
        simulations += len(pop) * K
        failed = int((~np.isfinite(f['loss'])).sum())
        if failed == len(pop) * K:
            raise RuntimeError('Every simulation failed. Run one by hand: the messages above say what the engine disliked.')
        f = explain(f)
        values = {k: np.asarray(v, float) for k, v in f.items() if np.ndim(v) == 1}

        # The elite brings its earlier seeds along, everybody else starts with these
        people = [known[i] if i < len(known) else Candidate(x, gen) for i, x in enumerate(pop)]
        for i, person in enumerate(people):
            for j, seed in enumerate(seeds):
                person.add(seed, {k: float(v[i * K + j]) for k, v in values.items()})
        losses = np.array([p.loss for p in people])
        ok = np.isfinite(losses)
        if not ok.any():
            raise RuntimeError('No candidate survived half of its seeds.')

        # Rank by mean + standard error: a good score on 8 seeds beats a slightly better one on 2
        spread = seed_spread(people)
        ranking = sorted(np.flatnonzero(ok), key=lambda i: score(people[i]))
        if FINAL_EXAM:
            everyone += [p for p in people if p.step == gen and np.isfinite(p.loss)]
        previous, elite = champion, []
        for i in ranking:
            if len(elite) < n_elite(len(pop)) and not any(np.array_equal(people[i].params, e.params) for e in elite):
                elite.append(people[i])
        champion, at = elite[0], int(ranking[0])
        if previous is None or champion is not previous:
            stagnation, note = 0, 'new best'
        else:
            stagnation, note = stagnation + 1, f'same best for {stagnation + 1}'
        children = pop if exam else next_population(pop, losses, np.array([e.params for e in elite]), stagnation, rng)

        best = dict(params=champion.params, loss=champion.loss, se=champion.loss_se(spread), step=champion.step, n_seeds=len(champion.runs))
        per_seed = champion.features()
        best['features'] = {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in per_seed.items()}
        n, right = best['n_seeds'], count_right(per_seed)
        seconds, mean_loss = time.time() - t0, float(losses[ok].mean())
        run.say(f"\n{LINE}\n[{gen}/{args.generations}]  best {best['loss']:.1f} +- {best['se']:.1f} ({n} seeds, from step {best['step']})   population mean {mean_loss:.1f}   {seconds / 60:.1f} min")
        note = 'final exam: ' + note if exam else note
        run.say(f"  {note}; noise seeds {seeds[0]} to {seeds[-1]}; the table shows the best candidate, averaged over all its seeds\n{THIN_LINE}\n{feature_table(best['features'], n)}")
        run.say(f"  seeds right: I {right['I']}, C {right['C']}, both {right['both']}, everything {right['everything']}, of the {n} of the best candidate"
                + (f'   {mood(stagnation)}: mutating harder' if mood(stagnation) != 'normal' else ''))
        if failed:
            run.say(f'  {failed} of {len(pop) * K} simulations failed and were left out')
        run.say(f"{THIN_LINE}\n{conductance_table(best['params'])}")
        by_candidate = {k: v.reshape(len(pop), K) for k, v in values.items()}
        run.save(dict(
            step=gen, params=best['params'], loss=best['loss'], loss_se=best['se'], note=note, population=pop.copy(), best_index=at, stagnation=stagnation,
            noise_seeds=seeds, runs=by_candidate, candidates={'loss': np.where(ok, losses, np.nan), 'n_seeds': np.array([len(p.runs) for p in people])},
            seeds=per_seed, right=verdict(per_seed), eeg=None if eeg is None else np.asarray(eeg)[at * K:(at + 1) * K],
            summary=summary_columns(gen, best['loss'], best['loss'], best['params'], best['features'], right, n, simulations, seconds,
                                    loss_se=best['se'], mean_loss=mean_loss, stagnation=stagnation),
        ), dict(population=children, elite=elite, best=best, stagnation=stagnation, simulations=simulations, rng=rng.get_state(),
                everyone=everyone, spread=spread, examined=exam))
        pop, known = children, elite

        if best['loss'] <= TARGET_LOSS and n == len(pool):
            status = f'Target loss {TARGET_LOSS} reached on all {n} seeds'
            break
    if champion:
        best = run.checkpoint['best']
        run.finish(status, best['step'], best['params'], best['loss'], best['features'], best['n_seeds'])


def evaluate_in_processes(points, seeds, simulate, workers):
    """For engines that run one simulation per process. simulate(label, free_log10, seed) -> features, or the reason (text) if it failed."""
    from concurrent.futures import ThreadPoolExecutor        # threads only wait for subprocesses, so they are all we need
    K = max(1, len(set(np.asarray(seeds).tolist())))
    labels = [f'candidate {i // K}, seed {s}' for i, s in enumerate(seeds)]
    with ThreadPoolExecutor(workers) as executor:
        results = list(executor.map(simulate, labels, points, (int(s) for s in seeds)))
    failures = [r for r in results if isinstance(r, str)]
    template = next((r for r in results if not isinstance(r, str)), {'loss': np.nan})
    f = {k: np.array([np.full(np.shape(v), np.nan) if isinstance(r, str) else r[k] for r in results]) for k, v in template.items()}
    return dict(f, failures=failures)


def run_simulation(command, folder, label, free_log10, duration_ms, seed, network_seed, timeout_s=3600):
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
                                   '--seed', str(seed), '--network_seed', str(network_seed), *conductances],
                                  cwd=folder, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout_s)
        except subprocess.TimeoutExpired:
            return f'  {label}: gave up after {timeout_s} s'
        if not os.path.exists(output):
            return f'  {label} left no output. Its last words:\n' + '\n'.join(done.stderr.strip().split('\n')[-6:])
        with open(output, 'rb') as f:
            data = pickle.load(f)
    sizes = [data['network_params'][name] for name in ('Npy', 'Ninh', 'Ntc', 'Nre')]
    eeg = data['eeg']
    if len(eeg['signal']) != round(duration_ms / CHUNK_MS):
        return f"  {label}: {len(eeg['signal'])} EEG samples instead of one per {CHUNK_MS:g} ms"
    _, features = loss_and_features(data['spikes']['tVec'], data['spikes']['idVec'], eeg['time'], eeg['signal'], sizes, duration_ms)
    return dict(features, eeg=eeg['signal'])
