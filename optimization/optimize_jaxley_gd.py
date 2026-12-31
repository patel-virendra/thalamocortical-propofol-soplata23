"""
Gradient descent on the thalamocortical propofol model (Jaxley).

    python optimize_jaxley_gd.py --gpu                                      # forward gradients: the one that works
    python optimize_jaxley_gd.py --gpu --method backprop                    # truncated backprop: the one that should have
    python optimize_jaxley_gd.py --gpu --method backprop --balance-grads    # same, with rates and EEG given equal votes
    python optimize_jaxley_gd.py --gpu --start random                       # from anywhere, after a random search (stage 0)

Both methods start from the same point, minimise the same loss and take the same Adam steps. Only the gradient
differs. Results land in results/gd_<method>[_random]_seed<seed>/ (see reporting.py).

A gradient only helps if there is a slope to follow. With --start random, stage 0 therefore simulates 96 random points once
and starts from the one with the best firing rates and switch time; the EEG does not count yet. Rates alone would pick networks
that never leave I: a quiet I state gets half of the rates right. Stage 0 is paid for with two iterations, so both starts, and
the GA, cost 1152 simulations.
"""
import argparse
import os
import time

import numpy as np

import jaxley_simulator as jx
from backprop_gradient import HORIZON_CHUNKS, SEED_CLIP, BackpropGradient
from forward_gradient import SEEDS_PER_SIDE, STEP_LOG10, ForwardGradient
from optimization_targets import CHUNK_MS, DEFAULT_SEED, DURATION_MS, FREE_DEFAULTS, STARTS, STEPS, TARGET_LOSS, random_points, verdict
from reporting import LINE, THIN_LINE, RunFolder, conductance_table, count_right, explain, feature_table, summary_columns

HERE = os.path.dirname(os.path.abspath(__file__))
SMOKE_TEST_MS = 4000.0

# Per method: learning rate, noise seeds, Adam momentum, and how many standard errors of "worse" trigger a step back.
DEFAULTS = {
    'forward':  dict(lr=0.1,  seeds=8, b1=0.5, rollback_se=2.0),       # b1 = 0.9 coasted straight past the minimum
    'backprop': dict(lr=0.03, seeds=8, b1=0.9, rollback_se=None),      # its loss noise would trigger a step back every time
}
ADAM_B2 = 0.9                        # short memory: with 0.999 a single gradient spike freezes a conductance for the whole run
WARMUP = (0.25, 0.625)               # fraction of lr in the first steps, while Adam is still guessing the gradient size
MIN_LR_SCALE = 0.05
STAGE0_RUNS = 96                     # one GPU batch
MAX_SCORES = 3                       # the best point is simulated at most this often before its score is taken at its word


class Adam:
    """Plain Adam. Twelve lines, no dependencies, and a state that fits in a pickle."""

    def __init__(self, b1, b2=ADAM_B2, n=5):
        self.b1, self.b2, self.state = b1, b2, (0, np.zeros(n), np.zeros(n))

    def step(self, grad, lr):
        t, m, v = self.state
        t, m, v = t + 1, self.b1 * m + (1 - self.b1) * grad, self.b2 * v + (1 - self.b2) * grad ** 2
        self.state = (t, m, v)
        return -lr * (m / (1 - self.b1 ** t)) / (np.sqrt(v / (1 - self.b2 ** t)) + 1e-8)


def clearly_worse(point, best, rollback_se):
    return point['loss'] - best['loss'] > rollback_se * np.hypot(point['se'], best['se'])


def score_again(best, est):
    """Average a repeat measurement into the best point. The lowest of many noisy scores is always partly luck: seed 64 once
    drew a 27.5 (a typical score there is 34.5) and spent nine iterations being sent home for not repeating it."""
    n, mean = best['n_scores'], lambda old, new: (best['n_scores'] * old + new) / (best['n_scores'] + 1)
    features = {k: mean(v, float(np.nanmean(est['centre'][k]))) for k, v in best['features'].items()}
    return dict(best, loss=mean(best['loss'], est['loss']), se=float(np.hypot(n * best['se'], est['loss_se']) / (n + 1)),
                grad=mean(best['grad'], est['grad_w']), features=features, n_scores=n + 1)


def stage_zero(run, simulator, noise, seed):
    """Monte Carlo search for a place to start: random points, one simulation each, judged by the rate and switch parts of the loss."""
    points = random_points(STAGE0_RUNS, np.random.default_rng(seed))
    f = simulator(points, noise, np.arange(STAGE0_RUNS) % len(noise))
    score = f['loss_rate'] + f['loss_switch']
    score = np.where(np.isfinite(score), score, np.inf)
    if not np.isfinite(score).any():
        raise RuntimeError('Every simulation of stage 0 blew up.')
    best = int(np.argmin(score))
    np.savez_compressed(run.path('stage0.npz'), points=points, best=best, **{k: v for k, v in f.items() if k != 'eeg'})
    run.say(f"\n{LINE}\nStage 0: {STAGE0_RUNS} random points. Rate + switch loss: median {np.median(score):.1f}, best {score[best]:.1f} (whole loss there {f['loss'][best]:.1f}, switch at {f['switch_s'][best]:.1f} s). "
            f"Starting from the best:\n{THIN_LINE}\n{conductance_table(points[best])}")
    return points[best]


def descend(run, gradient, iterations, lr, b1, rollback_se, start=FREE_DEFAULTS, simulations=0):
    """The optimization loop. gradient(w) returns loss, its standard error, the gradient, and the simulations behind them."""
    adam = Adam(b1)
    w, lr_scale, best = np.asarray(jx.to_w(start), float), 1.0, None      # simulations: spent before the first iteration
    suspect = None                   # a point that looks clearly worse, waiting for the best point to be scored again
    if run.checkpoint:
        c = run.checkpoint
        w, adam.state, lr_scale, best, simulations, suspect = (c[k] for k in ('w', 'adam', 'lr_scale', 'best', 'simulations', 'suspect'))
        run.say(f'Resuming after iteration {len(run.steps)}.')

    status = 'All iterations done'
    for it in range(len(run.steps) + 1, iterations + 1):
        t0 = time.time()
        est = gradient(w)
        est['centre'] = explain(est['centre'])
        loss, se, theta = est['loss'], est['loss_se'], np.asarray(jx.to_log10(w), float)
        simulations += est['n_planned']
        base_lr = lr * (WARMUP[it - 1] if it <= len(WARMUP) else 1.0)
        before, move = dict(w=w, grad=est['grad_w'], adam=adam.state, loss=loss, se=se, step=it), True

        # Better, clearly worse, or somewhere in the noise?
        if not np.isfinite(loss):
            if best is None:
                raise RuntimeError('Every simulation blew up at the starting point. That is not an optimizer problem.')
            note, lr_scale = 'every simulation blew up: back to the best point, half the step', max(MIN_LR_SCALE, lr_scale / 2)
            before, suspect = best, None
        elif suspect:
            best = score_again(best, est)
            if clearly_worse(suspect, best, rollback_se):
                note, lr_scale = f"step {best['step']} again: step {suspect['step']} really was worse, half the step from here", max(MIN_LR_SCALE, lr_scale / 2)
                before = best
            else:
                note, before = f"step {best['step']} again: it had been lucky, carrying on from step {suspect['step']}", suspect
            suspect = None
        elif best is None or loss < best['loss'] - 1e-4:
            note, lr_scale = 'new best', min(1.0, 2 * lr_scale)
            centre_means = {k: float(np.nanmean(v)) for k, v in est['centre'].items() if v.ndim == 1}
            best = dict(before, params=theta, features=centre_means, n_scores=1)
        elif rollback_se and clearly_worse(before, best, rollback_se):
            if best['n_scores'] < MAX_SCORES:
                note, suspect, move = f"looks clearly worse than step {best['step']}: scoring that one again first", before, False
            else:
                note, lr_scale = f"clearly worse than step {best['step']}: back to it, half the step", max(MIN_LR_SCALE, lr_scale / 2)
            before = best
        else:
            note = 'within the noise of the best'
        adam.state = before['adam']
        w_next = before['w'] + adam.step(before['grad'], base_lr * lr_scale) if move else before['w']
        theta_next = np.asarray(jx.to_log10(w_next), float)

        # Write it down
        centre, seconds = est['centre'], time.time() - t0
        means = {k: float(np.nanmean(v)) if np.isfinite(v).any() else np.nan for k, v in centre.items() if v.ndim == 1}
        right, n = count_right(centre), len(centre['loss'])
        best_loss = best['loss']
        run.say(f'\n{LINE}\n[{it}/{iterations}]  loss {loss:.1f} +- {se:.1f} (all {est["n_runs"]} runs)   best {best_loss:.1f} (step {best["step"]})   {seconds / 60:.1f} min')
        run.say(f'  {note}\n{THIN_LINE}')
        run.say(feature_table(means, n))
        run.say(f"  seeds right: I {right['I']}, C {right['C']}, both {right['both']}, everything {right['everything']}, of the {n} at this point")
        run.say(f'{THIN_LINE}\n{conductance_table(theta, theta_next)}')
        if est['n_runs'] < est['n_planned']:
            run.say(f"  {est['n_planned'] - est['n_runs']} of {est['n_planned']} simulations blew up and were left out")
        if 'seed_gradient_norms' in est['details']:
            norms = est['details']['seed_gradient_norms'].max(axis=1)
            run.say(f'  gradient size per seed: {norms.min():.0e} to {norms.max():.0e}')
        run.save(dict(
            step=it, params=theta, params_next=theta_next, loss=loss, loss_se=se, note=note, grad_w=est['grad_w'], lr=base_lr * lr_scale,
            seeds=centre, right=verdict(centre), **est['details'],
            summary=summary_columns(it, loss, best_loss, theta, means, right, n, simulations, seconds, loss_se=float(se), lr=base_lr * lr_scale),
        ), dict(w=w_next, adam=adam.state, lr_scale=lr_scale, best=best, suspect=suspect, simulations=simulations))
        w = w_next
        if best['loss'] <= TARGET_LOSS:
            status = f'Target loss {TARGET_LOSS} reached'
            break

    if best:
        run.finish(status, best['step'], best['params'], best['loss'], best['features'])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--method', choices=['forward', 'backprop'], default='forward', help='how the gradient is measured (default: forward)')
    p.add_argument('--balance-grads', action='store_true', help='backprop only: rate terms and EEG terms get separate, equally weighted gradients')
    p.add_argument('--iterations', type=int, help=f'default: {STEPS}, or {STEPS - 2} after stage 0 (forward gradients take about 15 min each on an RTX 4050)')
    p.add_argument('--start', choices=STARTS, default='published', help='published values, or the best of 96 random points (default: published)')
    p.add_argument('--lr', type=float, help='Adam learning rate (default: 0.1 forward, 0.03 backprop)')
    p.add_argument('--probe', type=float, help=f'forward only: how far each conductance is moved to measure a slope, in log10 (default: {STEP_LOG10})')
    p.add_argument('--seeds', type=int, help='noise seeds at the current point (default: 8)')
    p.add_argument('--seed', type=int, default=DEFAULT_SEED, help=f'first noise seed; the others follow it (default: {DEFAULT_SEED})')
    p.add_argument('--output', help='results folder (default: results/gd_<method>[_random]_seed<seed>)')
    p.add_argument('--resume', action='store_true', help='continue the run in the results folder')
    p.add_argument('--gpu', action='store_true', help='run on the GPU')
    p.add_argument('--smoke-test', action='store_true', help='16 cells and 4 s: checks the plumbing, not the neuroscience')
    args = p.parse_args()
    if args.balance_grads and args.method != 'backprop':
        p.error('--balance-grads belongs to --method backprop (forward gradients weigh every loss term by its certainty already)')
    if args.probe is not None and (args.method != 'forward' or args.probe <= 0):
        p.error('--probe is a positive number and belongs to --method forward')
    cfg = DEFAULTS[args.method]
    probe = args.probe or STEP_LOG10
    lr, n_seeds = args.lr or cfg['lr'], args.seeds or cfg['seeds']
    if args.method == 'forward' and n_seeds < SEEDS_PER_SIDE:
        p.error(f'forward gradients need at least {SEEDS_PER_SIDE} seeds')

    jx.use_device(args.gpu)
    duration = SMOKE_TEST_MS if args.smoke_test else DURATION_MS
    name = args.method + ('_balanced' if args.balance_grads else '')
    gradient_settings = (dict(step_log10=probe, seeds_per_side=SEEDS_PER_SIDE) if args.method == 'forward' else
                         dict(horizon_ms=HORIZON_CHUNKS * CHUNK_MS, seed_clip=SEED_CLIP, balance_grads=args.balance_grads))
    run = RunFolder(args.output or os.path.join(HERE, 'results', f'gd_{name}{"_random" if args.start == "random" else ""}_seed{args.seed}'), f'gd_{name}', dict(
        engine='jaxley', start=args.start, seed=args.seed, seeds=n_seeds, lr=lr, adam_b1=cfg['b1'], adam_b2=ADAM_B2, rollback_se=cfg['rollback_se'],
        max_scores=MAX_SCORES if cfg['rollback_se'] else None, duration_ms=duration, **gradient_settings), args.resume)

    env = jx.build_env(args.seed, small=args.smoke_test)
    noise = jx.noise_batch(env, duration, range(args.seed, args.seed + n_seeds))
    simulator = jx.BatchSimulator(env, duration)
    if args.method == 'forward':
        gradient = ForwardGradient(simulator, noise, probe)
    else:
        gradient = BackpropGradient(env, noise, duration, balance=args.balance_grads)
    start, spent = FREE_DEFAULTS, STAGE0_RUNS if args.start == 'random' else 0
    iterations = args.iterations or STEPS - (spent // gradient.runs_per_step if args.method == 'forward' else 0)
    run.say(f'Gradient descent, {name.replace("_", ", ")}: {iterations} iterations of {gradient.runs_per_step} simulations of {duration / 1000:g} s, '
            f'lr {lr}, noise seeds {args.seed} to {args.seed + n_seeds - 1}, {args.start} start')
    if spent and not run.checkpoint:
        start = stage_zero(run, simulator, noise, args.seed)
    descend(run, gradient, iterations, lr, cfg['b1'], cfg['rollback_se'], start, spent)


if __name__ == '__main__':
    main()
