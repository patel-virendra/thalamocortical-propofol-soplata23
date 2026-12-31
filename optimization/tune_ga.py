"""
Where do the GA's settings come from? From here, and not from the author's gut.

A GA run takes hours, so its settings cannot be compared on the real network. Instead:

    python tune_ga.py simulate --gpu        # 1. real simulations all over the search space (resumable, 31 min per batch of 96)
    python tune_ga.py simulate --gpu --test # the same for a test set: 192 simulations that no stand-in is ever built from
    python tune_ga.py check                 # 2. two stand-ins for the network: do they predict simulations they have not seen?
    python tune_ga.py ablation              # 3. change one setting at a time, 200 GA runs per setting and case
    python tune_ga.py search                # 4. random combinations; the finalists are compared on fresh GA runs

A stand-in answers in microseconds what the network answers in minutes: "these conductances, one noise seed, which rates,
waves and switch time?" There are two, and they fail in opposite ways. "Smooth" fits curves, so it can promise too much between
and beyond the data. "Neighbours" only ever returns a real simulation from nearby, so it promises nothing it has not seen, but
it is coarse. Every setting is also tried from both starts: around the published values, and completely random. A setting is worth
adopting if it helps in all four cases, and then it still has to prove itself on the real network.

Every GA run has the full budget (1152 simulations, 8 noise seeds). It is judged by the true loss of its winner: the mean of 1500
new draws, not the loss the GA reports. The recordings are kept, so a new loss or new windows do not need new simulations.
"""
import argparse
import csv
import glob
import os
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')        # many small jobs side by side
if '--gpu' not in sys.argv:
    os.environ.setdefault('JAX_PLATFORMS', 'cpu')

import numpy as np
from scipy.spatial.distance import cdist

import ga_engine as ga
from optimization_targets import DEFAULT_SEED, DURATION_MS, FREE_BOUNDS, POP_SIZES, STARTS, STEPS, SWITCH_BAND_MS, SWITCH_WEIGHT, verdict
from reporting import LOSS_PARTS, RATES, STATE, WAVES, explain

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDER = os.path.join(HERE, 'results', 'ga_tuning')
LOW, SPAN = FREE_BOUNDS[:, 0].astype(float), (FREE_BOUNDS[:, 1] - FREE_BOUNDS[:, 0]).astype(float)

BATCH = 96                           # simulations at once; fits in 6 GB of VRAM
BROAD_BATCHES = 8                    # these cover the whole box evenly, the later ones look closer where the loss is low
NOISE_SEEDS = 16                     # per batch, all new, none used by an optimizer or by the final exam
TEST_BATCHES = 2
DESIGN = {'training': (DEFAULT_SEED + 1, 51000), 'test': (DEFAULT_SEED, 50000)}      # seed of the points, first noise seed


# ---------------------------------------------------------------------------------------------------------------------
# 1. Real simulations
# ---------------------------------------------------------------------------------------------------------------------
def load_simulations(folder=FOLDER):
    """Every simulation so far, scored with today's loss: points (N, 5) in log10, features {name: (N,)}, batch number (N,)."""
    import jax
    import jax.numpy as jnp
    from features_jaxley import make_loss_fn
    loss_fn = make_loss_fn(DURATION_MS, POP_SIZES)
    score = jax.jit(jax.vmap(lambda eeg, spikes: loss_fn(eeg, spikes, spikes[:, 2])[1]))
    points, features, batch = [], [], []
    for k, path in enumerate(sorted(glob.glob(os.path.join(folder, 'simulations_*.npz')))):
        z = np.load(path)
        f = score(jnp.asarray(z['eeg']), jnp.asarray(z['spikes'], jnp.float32))
        points.append(z['points'])
        features.append({name: np.asarray(v, float) for name, v in f.items() if np.ndim(v) == 1})
        batch.append(np.full(len(z['points']), k))
    if not points:
        raise SystemExit(f'No simulations in {folder}. Run "python tune_ga.py simulate --gpu" first.')
    return np.concatenate(points), {k: np.concatenate([f[k] for f in features]) for k in features[0]}, np.concatenate(batch)


def next_points(number, folder, seed=DESIGN['training'][0]):
    """Batches 0 to 7: a Sobol sequence over the whole box. Later ones: around the best tenth so far, where 'best' is the average
    loss of the 10 nearest simulations. A single simulation is mostly luck."""
    if number < BROAD_BATCHES:
        from scipy.stats import qmc
        u = qmc.Sobol(5, seed=seed).random(1024)[number * BATCH:(number + 1) * BATCH]           # Sobol likes powers of 2
        return LOW + SPAN * u
    points, f, _ = load_simulations(folder)
    u, loss = (points - LOW) / SPAN, np.where(np.isfinite(f['loss']), f['loss'], 1e3)
    near = np.argsort(((u[:, None] - u[None]) ** 2).sum(axis=2), axis=1)[:, :10]
    best = np.argsort(np.minimum(loss, 1e3)[near].mean(axis=1))[:len(u) // 10]
    rng = np.random.default_rng([seed, number])
    return LOW + SPAN * np.clip(u[rng.choice(best, BATCH)] + rng.normal(0, 0.10, (BATCH, 5)), 0, 1)


def simulate(args):
    import time
    import jaxley_simulator as jx
    jx.use_device(args.gpu)
    folder, batches = (os.path.join(args.folder, 'test'), TEST_BATCHES) if args.test else (args.folder, args.batches)
    point_seed, noise_seed = DESIGN['test' if args.test else 'training']
    os.makedirs(folder, exist_ok=True)
    env = jx.build_env(DEFAULT_SEED)
    simulator = jx.BatchSimulator(env, DURATION_MS)
    for number in range(batches):
        path = os.path.join(folder, f'simulations_{number:02d}.npz')
        if os.path.exists(path):
            continue
        start = time.time()
        points = next_points(number, folder, point_seed)
        seeds = noise_seed + NOISE_SEEDS * number + np.arange(NOISE_SEEDS)
        index = np.arange(BATCH) % NOISE_SEEDS
        spikes, eeg = simulator.record(points, jx.noise_batch(env, DURATION_MS, seeds), index)
        np.savez_compressed(path + '.part.npz', points=points, noise_seeds=seeds[index], spikes=spikes.astype(np.int16), eeg=eeg.astype(np.float32))
        os.replace(path + '.part.npz', path)          # an interrupted run leaves no half batch behind
        print(f'batch {number + 1} of {batches} ({"whole box" if number < BROAD_BATCHES else "near the best"}): {(time.time() - start) / 60:.1f} min', flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# 2. Stand-ins for the network
# ---------------------------------------------------------------------------------------------------------------------
SMOOTH = [k for k in RATES + WAVES if k != 'slow_I_slow_C']      # what the smooth stand-in predicts; the ratio follows from it
KEEP = list(dict.fromkeys(['loss', *LOSS_PARTS, *RATES, *WAVES, *STATE]))


def usable(points, f):
    ok = np.isfinite(f['loss'])
    return points[ok], {k: f[k][ok] for k in KEEP}


class Neighbours:
    """Returns one of the 32 nearest real simulations, picked at random, near ones more often. With 8 the GA found places where all
    eight had been lucky."""
    K = 32

    def __init__(self, points, features, rng):
        self.points, self.f = usable(points, features)
        self.rng = rng

    def __call__(self, x):
        d = cdist(x / SPAN, self.points / SPAN, 'sqeuclidean')
        near = np.argpartition(d, self.K, axis=1)[:, :self.K]
        d = np.take_along_axis(d, near, axis=1)
        w = np.exp(-d / (2 * np.median(d, axis=1, keepdims=True) + 1e-12))
        pick = (np.cumsum(w, axis=1) < self.rng.random((len(x), 1)) * w.sum(axis=1, keepdims=True)).sum(axis=1)
        return {k: v[near[np.arange(len(x)), np.minimum(pick, self.K - 1)]] for k, v in self.f.items()}


class Smooth:
    """First the switch time (its distribution, by logistic regression), then the log of every rate and wave given conductances and
    switch time (quadratic regression), plus the leftover of a similar real simulation as noise."""

    def __init__(self, points, features, rng):
        points, f = usable(points, features)
        self.rng, self.switch = rng, f['switch_s']
        lo, hi = self.switch.min(), self.switch.max()
        self.cuts = np.r_[lo + 0.1, np.linspace(lo + 1, hi - 1, 14), hi - 0.1]
        q = self.quadratic(points)
        self.cdf = np.stack([self.logistic(q, self.switch < c) for c in self.cuts], axis=1)
        a = np.c_[q, self.time(self.switch)]
        y = np.log(np.maximum(np.stack([f[k] for k in SMOOTH], axis=1), 0.05))
        self.b = np.linalg.solve(a.T @ a + 0.3 * np.eye(a.shape[1]), a.T @ y)
        self.rest, self.where = y - a @ self.b, np.c_[(points - LOW) / SPAN, self.switch / 10]
        self.low, self.high = np.log(np.maximum(y_range(f, 0), 0.05)), np.log(y_range(f, 100))

    @staticmethod
    def quadratic(x):
        u = 2 * (x - LOW) / SPAN - 1
        i, j = np.triu_indices(5)
        return np.c_[np.ones(len(u)), u, u[:, i] * u[:, j]]

    def time(self, t):
        knots = np.r_[self.cuts[0], np.array(SWITCH_BAND_MS) / 1000, self.cuts[-1]]
        return np.c_[tuple(np.clip(t, a, b) - a for a, b in zip(knots[:-1], knots[1:]))
                     + ((t <= self.cuts[0]).astype(float), (t >= self.cuts[-1]).astype(float))]

    @staticmethod
    def logistic(a, y, ridge=0.3):
        b, penalty = np.zeros(a.shape[1]), ridge * np.eye(a.shape[1])
        penalty[0, 0] = 1e-3
        for _ in range(30):
            p = 1 / (1 + np.exp(-np.clip(a @ b, -30, 30)))
            b += np.linalg.solve((a * (p * (1 - p))[:, None]).T @ a + penalty, a.T @ (y - p) - penalty @ b)
        return b

    def __call__(self, x):
        q = self.quadratic(x)
        p = np.maximum.accumulate(1 / (1 + np.exp(-np.clip(q @ self.cdf, -30, 30))), axis=1)
        bins = (p < self.rng.random((len(x), 1))).sum(axis=1)                              # between which two cuts did it switch?
        edges = np.r_[self.switch.min(), self.cuts, self.switch.max()]
        t = edges[bins] + self.rng.random(len(x)) * (edges[bins + 1] - edges[bins])
        t = np.where(bins == 0, edges[0], np.where(bins == len(self.cuts), edges[-1], t))
        d = cdist(np.c_[(x - LOW) / SPAN, t / 10], self.where, 'sqeuclidean')
        near = np.argpartition(d, 20, axis=1)[:, :20]
        rest = self.rest[near[np.arange(len(x)), self.rng.integers(0, 20, len(x))]]
        y = np.exp(np.clip(np.c_[q, self.time(t)] @ self.b + rest, self.low, self.high))   # nothing beyond what was ever simulated
        f = {k: y[:, i] for i, k in enumerate(SMOOTH)}
        f['slow_I_slow_C'] = f['rms_slow_I'] / f['rms_slow_C']
        first, last = np.array(SWITCH_BAND_MS) / 1000
        f.update(switch_s=t, c_fraction=1 - t / t.max(), n_transitions=np.ones(len(t)), loss=np.zeros(len(t)),
                 loss_switch=SWITCH_WEIGHT * np.maximum(0, np.maximum(first - t, t - last)))
        e = explain(f)
        f['loss_rate'] = sum(e[f'loss_{p}_{s}'] for p in ('PY', 'IN', 'TC', 'RE') for s in 'IC')
        f['loss_slow'] = e['loss_slow_I'] + e['loss_slow_C'] + e['loss_slow_ratio']
        f['loss_fast'] = e['loss_fast_I'] + e['loss_fast_C']
        f['loss'] = sum(f[k] for k in ('loss_rate', 'loss_slow', 'loss_fast', 'loss_switch'))
        return f


def y_range(f, percentile):
    return np.array([np.percentile(f[k], percentile) for k in SMOOTH])


STAND_INS = {'smooth': Smooth, 'neighbours': Neighbours}


def check(args):
    """Does a stand-in predict real simulations it was not built from? Tenfold cross-validation, and the separate test set."""
    from scipy.stats import spearmanr
    band = np.array(SWITCH_BAND_MS) / 1000

    def predict(model, x):
        out = model(np.repeat(x, 100, axis=0))
        in_band = (out['switch_s'] >= band[0]) & (out['switch_s'] <= band[1])
        return np.stack([out['loss'], in_band]).reshape(2, -1, 100).mean(axis=2)

    def compare(title, predicted, f, parts):
        loss, in_band, real = *predicted, f['loss']
        print(f'\n{title}: rank correlation with single unseen simulations {spearmanr(loss, real)[0]:.2f}\n  predicted loss   real loss        switch in band, predicted / real     n')
        for part in np.array_split(np.argsort(loss), parts):
            hit = np.mean((f['switch_s'][part] >= band[0]) & (f['switch_s'][part] <= band[1]))
            print(f'  {loss[part].mean():10.1f}   {real[part].mean():8.1f} +- {real[part].std() / len(part) ** 0.5:4.1f}   {in_band[part].mean():14.2f} / {hit:.2f} {len(part):18d}')

    points, f = usable(*load_simulations(args.folder)[:2])
    fold = np.random.default_rng(0).permutation(len(points)) % 10
    print(f"{len(points)} real simulations, loss {f['loss'].min():.1f} to {f['loss'].max():.0f}, {100 * np.mean(f['loss'] < 30):.0f}% below 30")
    test = usable(*load_simulations(os.path.join(args.folder, 'test'))[:2])
    for name, StandIn in STAND_INS.items():
        predicted = np.empty((2, len(points)))
        for k in range(10):
            predicted[:, fold == k] = predict(StandIn(points[fold != k], {q: v[fold != k] for q, v in f.items()}, np.random.default_rng(k)), points[fold == k])
        compare(f'{name}, cross-validation', predicted, f, 8)
        compare(f'{name}, test set', predict(StandIn(points, f, np.random.default_rng(0)), test[0]), test[1], 4)


# ---------------------------------------------------------------------------------------------------------------------
# 3. and 4. GA settings
# ---------------------------------------------------------------------------------------------------------------------
# Candidates x seeds is always 48, the budget of one step of gradient descent.
CHOICES = {
    'pop_size': [12, 16, 24, 48],
    'INIT_SIGMA': [0.10, 0.20, 0.30, 0.40],
    'ELITE': [0.05, 0.15, 0.25],
    'POLISH': [0.0, 0.20, 0.40],
    'POLISH_SIGMA': [0.03, 0.06],
    'TOURNAMENT': [2, 3, 5],
    'CROSSOVER_P': [0.50, 0.80, 1.00],
    'BLX_ALPHA': [0.0, 0.30, 0.50],
    'MUTATION_P': [0.20, 0.50, 0.80],
    'mutation_size': [0.25, 0.50, 1.00, 1.50],                 # times MUTATION_SIGMA
    'RANK_SE': [0.0, 1.0, 2.0],
    'FINAL_EXAM': [False, True],
}
CASES = [(name, start) for name in STAND_INS for start in STARTS]
CURRENT = {k: {'pop_size': 24, 'mutation_size': 1.0}[k] if k.islower() else getattr(ga, k) for k in CHOICES}


class Silent:
    """A RunFolder without the folder."""

    def __init__(self, *_):
        self.steps, self.checkpoint = [], None

    def say(self, *_):
        pass

    def save(self, record, checkpoint):
        self.steps.append(None)
        self.checkpoint = checkpoint

    finish = say


def start_worker(points, features):
    global DATA
    DATA = points, features
    ga.RunFolder = Silent


def one_job(job):
    """One GA run on one stand-in -> true loss, reported loss, share of draws with both states right, share with everything right."""
    settings, name, start, seed = job
    points, f = DATA
    # Each GA run gets a stand-in built from another resample of the simulations: luck in the data should not pick the winner
    i = np.random.default_rng([seed, 1]).integers(0, len(points), len(points))
    if name == 'neighbours':
        i = np.unique(i)
    model = STAND_INS[name](points[i], {k: v[i] for k, v in f.items()}, np.random.default_rng([seed, 2]))
    normal = {'normal': 0.12, 'stagnating': 0.18, 'stuck': 0.24}
    for k, v in settings.items():
        if k.isupper():
            setattr(ga, k, v)
    ga.MUTATION_SIGMA = {k: v * settings['mutation_size'] for k, v in normal.items()}
    n = settings['pop_size']
    ga_run, kept = argparse.Namespace(output='-', seed=seed, pop_size=n, seeds=48 // n, generations=STEPS, start=start, resume=False), []
    ga.RunFolder = lambda *a: kept.append(Silent()) or kept[0]
    ga.evolve('standin', lambda x, seeds: model(x), ga_run, DURATION_MS)
    best = kept[0].checkpoint['best']
    model.rng = np.random.default_rng([seed, 3])
    out = model(np.tile(best['params'], (1500, 1)))
    right = verdict(out)
    return out['loss'].mean(), best['loss'], right['both'].mean(), right['everything'].mean()


def run_all(pool, all_settings, seeds, job=None):
    """-> array (settings, 4 cases, seeds, 4 results). Every setting gets the same seeds, so they can be compared pair by pair."""
    jobs = [(s, *case, seed) for s in all_settings for case in CASES for seed in seeds]
    done = pool.map(job or one_job, jobs, chunksize=8)
    return np.array(done).reshape(len(all_settings), len(CASES), len(seeds), 4)


def describe(settings, current=CURRENT):
    return ', '.join(f'{k} {v:g}' if type(v) in (int, float) else f'{k} {v}' for k, v in settings.items() if v != current[k]) or 'current settings'


def report(settings, results, path, current=CURRENT):
    """Settings against the first one, which is the current one. Differences are paired; +- is one standard error."""
    print(f"\n{'true loss of the winner':<62}" + ''.join(f'{name + ", " + start:>28}' for name, start in CASES) + f"\n{'':<62}" + f"{'loss':>12}{'difference':>16}" * len(CASES))
    rows = []
    for s, r in zip(settings, results):
        loss, d = r[:, :, 0], r[:, :, 0] - results[0][:, :, 0]
        root = np.sqrt(loss.shape[1])
        cells = [(loss[k].mean(), loss[k].std(ddof=1) / root, d[k].mean(), d[k].std(ddof=1) / root) for k in range(len(CASES))]
        print(f'{describe(s, current)[:61]:<62}' + ''.join(f'{a:12.1f}{c:+9.1f} +- {e:3.1f}' for a, _, c, e in cells))
        rows.append({**s, **{f'{name}_{start}_{q}': v for (name, start), c, x in zip(CASES, cells, r) for q, v in zip(
            ('true_loss', 'se', 'difference', 'difference_se', 'reported_loss', 'both_right', 'everything_right'), (*c, *x[:, 1:].mean(axis=0)))}, 'runs': loss.shape[1]})
    with open(path, 'w', newline='') as out:
        table = csv.DictWriter(out, rows[0].keys())
        table.writeheader()
        table.writerows(rows)
    print(f'\nSaved: {path}')


def with_workers(work):
    def command(args):
        import multiprocessing
        points, f, _ = load_simulations(args.folder)
        points, f = usable(points, f)
        print(f'{len(points)} real simulations, {args.workers} processes', flush=True)
        with multiprocessing.get_context('spawn').Pool(args.workers, start_worker, (points, f)) as pool:
            work(pool, args)
    return command


@with_workers
def ablation(pool, args):
    settings = [CURRENT] + [{**CURRENT, k: v} for k, values in CHOICES.items() for v in values if v != CURRENT[k]]
    report(settings, run_all(pool, settings, range(args.runs)), os.path.join(args.folder, 'ablation.csv'))


@with_workers
def search(pool, args):
    """Many combinations on a few GA runs, the best on more, the finalists on fresh ones. The last round decides: the best of 150
    combinations on 40 runs is partly the luckiest."""
    rng = np.random.default_rng(DEFAULT_SEED)
    settings = [CURRENT] + [{k: v[rng.integers(len(v))] for k, v in CHOICES.items()} for _ in range(149)]
    first = 100000
    for keep, runs in ((15, args.runs // 5), (3, args.runs)):
        r = run_all(pool, settings, range(first, first + runs))[:, :, :, 0].mean(axis=2)
        first += runs
        order = np.argsort((r / r[0]).mean(axis=1))              # all four cases count the same
        settings = [CURRENT] + [settings[i] for i in order if i != 0][:keep]
        print(f'{len(order)} combinations on {runs} GA runs each: the best {keep} go on', flush=True)
    report(settings, run_all(pool, settings, range(first, first + 2 * args.runs)), os.path.join(args.folder, 'search.csv'))
    for i, s in enumerate(settings[1:], 1):
        print(f'finalist {i}: {s}')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=['simulate', 'check', 'ablation', 'search'])
    p.add_argument('--folder', default=FOLDER)
    p.add_argument('--batches', type=int, default=14, help='simulate: total number of batches of 96 (default: 14)')
    p.add_argument('--test', action='store_true', help='simulate: make the test set')
    p.add_argument('--gpu', action='store_true', help='simulate: run on the GPU')
    p.add_argument('--runs', type=int, default=200, help='ablation, search: GA runs per setting and case (default: 200)')
    p.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 4), help='ablation, search: processes (default: all cores but 4)')
    args = p.parse_args()
    {'simulate': simulate, 'check': check, 'ablation': ablation, 'search': search}[args.command](args)


if __name__ == '__main__':
    main()
