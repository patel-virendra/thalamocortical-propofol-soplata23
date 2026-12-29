"""
Everything an optimizer writes down. GA and GD use the same folder layout, so one figure script can read them all:

    config.json     what was run: method, seed, settings, protocol, targets, loss weights
    run.log         the short story, one feature table per step (what you see on the screen)
    progress.csv    one row per step: loss and every term in it, runs in the right state, conductances, rates, waves
    history.pkl     everything: every simulation's loss and features, slopes or gradients, populations, EEG traces
    best.json       the best point, target by target
    code.zip        the optimizer and simulator scripts that produced all this, because 'uncommitted changes' is not a citation

Read them back with load_run(folder). Only the five free conductances appear anywhere: the frozen ones have nothing to say.
"""
import csv
import glob
import json
import os
import pickle
import subprocess
import sys
import time
import zipfile

import numpy as np

import optimization_targets as targets
from features_numpy import band_violation
from optimization_targets import (EEG_TARGETS, FREE_LABELS, FREE_NAMES, POPULATION_WEIGHTS, POPULATIONS, RATE_WEIGHTS, SWITCH_WEIGHT, TARGET_RATES,
                                  times_published, verdict)

RATES = [f'r_{pop.lower()}_{state}' for pop in POPULATIONS for state in ('I', 'C')]
WAVES = ['rms_slow_I', 'rms_slow_C', 'slow_I_slow_C', 'rms_fast_I', 'rms_fast_C']
STATE = ['switch_s', 'c_fraction', 'n_transitions']
LOSS_PARTS = ['loss_rate', 'loss_slow', 'loss_fast', 'loss_switch']
LINE = '=' * 82
PROJECT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
THIN_LINE = '  ' + '-' * 80


def _jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f'cannot store {type(x)} as JSON')


def _write(path, write, mode='w'):
    """Write next door, then swap: a power cut leaves the old file, not half of the new one."""
    with open(path + '.tmp', mode) as f:
        write(f)
    os.replace(path + '.tmp', path)


class RunFolder:
    """One optimization run on disk."""

    def __init__(self, folder, method, settings, resume=False):
        self.folder, self.steps, self.checkpoint = folder, [], None
        self.path = lambda name: os.path.join(folder, name)
        self.config = dict(method=method, settings=settings, **describe_problem())
        if os.path.exists(self.path('history.pkl')):
            if not resume:
                raise SystemExit(f'{folder} already holds a run. Add --resume to continue it, or choose another --output.')
            old = load_run(folder)
            if old['config']['problem'] != self.config['problem']:
                raise SystemExit(f'Cannot resume {folder}: the loss, targets or protocol have changed since it started. Start a new run.')
            changed = {k: (old['config']['settings'].get(k), v) for k, v in settings.items() if old['config']['settings'].get(k) != v}
            if old['config']['method'] != method or changed:
                raise SystemExit(f'Cannot resume {folder}: it was started as {old["config"]["method"]!r}; settings that differ (old, new): {changed}')
            self.steps, self.checkpoint = old['steps'], old['checkpoint']
        elif resume:
            raise SystemExit(f'Nothing to resume in {folder}.')
        os.makedirs(folder, exist_ok=True)
        self._log = open(self.path('run.log'), 'a', buffering=1)
        if not self.steps:
            _write(self.path('config.json'), lambda f: json.dump(self.config, f, indent=2, default=_jsonable))
            with zipfile.ZipFile(self.path('code.zip'), 'w', zipfile.ZIP_DEFLATED) as z:
                for pattern in ('optimization/*.py', '*-implementation/*.py', 'NEURON-implementation/mod-files/*.mod'):
                    for script in sorted(glob.glob(pattern, root_dir=PROJECT)):
                        z.write(os.path.join(PROJECT, script), script)

    def say(self, text=''):
        print(text, flush=True)
        self._log.write(text + '\n')

    def save(self, record, checkpoint):
        """Adds one step and rewrites history.pkl and progress.csv. A few MB; cheap next to 20 minutes of simulation."""
        self.steps.append(record)
        self.checkpoint = checkpoint
        _write(self.path('history.pkl'), lambda f: pickle.dump(dict(config=self.config, steps=self.steps, checkpoint=checkpoint), f), 'wb')

        def rows(f):
            table = csv.DictWriter(f, fieldnames=list(record['summary']))
            table.writeheader()
            table.writerows({k: f'{v:.6g}' if isinstance(v, float) else v for k, v in s['summary'].items()} for s in self.steps)
        _write(self.path('progress.csv'), rows)

    def finish(self, status, best_step, best_params, best_loss, best_features, n_seeds=None):
        """best_features: one value per feature, from explain(), averaged over the n_seeds seeds that point was simulated with."""
        _write(self.path('best.json'), lambda f: json.dump(dict(
            method=self.config['method'], status=status, step=best_step, loss=best_loss, simulations=self.steps[-1]['summary']['simulations'],
            log10=dict(zip(FREE_NAMES, map(float, best_params))),
            times_published=dict(zip(FREE_NAMES, times_published(best_params))),
            targets=feature_rows(best_features), features=best_features), f, indent=2, default=_jsonable))
        self.say(f'\n{LINE}\n{status}. Best point: step {best_step}, loss {best_loss:.2f}\n{THIN_LINE}')
        self.say(feature_table(best_features, n_seeds or self.config['settings'].get('seeds', 1)))
        self.say(f'{THIN_LINE}\n{conductance_table(best_params)}\n{LINE}')
        self.say(f'  Saved in {self.folder}')


def load_run(folder):
    """{'config', 'steps', 'checkpoint'} of a finished or running optimization."""
    with open(os.path.join(folder, 'history.pkl'), 'rb') as f:
        return pickle.load(f)


def describe_problem():
    """Protocol, targets and software: a result nobody can trace back is an anecdote."""
    def git(*args):
        out = subprocess.run(['git', *args], cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True)
        return out.stdout.strip() if out.returncode == 0 else 'unknown'
    keys = ('DURATION_MS', 'I_WINDOW_MS', 'C_WINDOW_MS', 'SWITCH_BAND_MS', 'TARGET_RATES', 'RATE_WEIGHTS', 'POPULATION_WEIGHTS', 'EEG_TARGETS',
            'SWITCH_WEIGHT', 'TARGET_LOSS', 'STATE_DETECTION', 'VERDICT_LIMITS')
    return dict(problem={k.lower(): getattr(targets, k) for k in keys},
                conductances=dict(names=FREE_NAMES, published_log10=targets.FREE_DEFAULTS, bounds_log10=targets.FREE_BOUNDS),
                started=time.strftime('%Y-%m-%d %H:%M'), command=' '.join(sys.argv), git_commit=git('rev-parse', '--short', 'HEAD'),
                uncommitted_changes=bool(git('status', '--porcelain', '-uno')))


# ---------------------------------------------------------------------------------------------------------------------
# Small pieces of text
# ---------------------------------------------------------------------------------------------------------------------
def count_right(features):
    """How many runs have the I state, the C state, both, and everything right."""
    return {k: int(np.sum(v)) for k, v in verdict(features).items()}


def summary_columns(step, loss, best_loss, params, features, right, n_runs, simulations, seconds, **extra):
    """One row of progress.csv. features: one number per feature."""
    return dict(step=step, loss=float(loss), best_loss=float(best_loss), **extra, runs=n_runs,
                **{f'right_{k}': v for k, v in right.items()},
                **{f'x_{name}': float(x) for name, x in zip(FREE_NAMES, times_published(params))},
                **{k: float(features[k]) for k in dict.fromkeys(LOSS_PARTS + TERM_LOSSES + RATES + WAVES + STATE)},
                simulations=simulations, seconds=float(seconds))


# ---------------------------------------------------------------------------------------------------------------------
# The feature table: every term of the loss, one row each. If it is not in this table, the optimizer does not care about it.
# ---------------------------------------------------------------------------------------------------------------------
RATE_OK = 0.25                       # a rate within 25% of its target counts as ok (the loss itself has no such mercy)
STATE_TITLES = {'I': 'I state ({:g} to {:g} s)'.format(*(t / 1000 for t in targets.I_WINDOW_MS)),
                'C': 'C state ({:g} to {:g} s)'.format(*(t / 1000 for t in targets.C_WINDOW_MS)), 'both': 'Whole run'}


def _loss_terms():
    """[(key, state, label, feature, target)] in table order. A target is one number (rates) or a (low, high) band."""
    rows = []
    for state in ('I', 'C'):
        rows += [(f'{p}_{state}', state, f'{p} rate (Hz)', f'r_{p.lower()}_{state}', TARGET_RATES[f'{p}_{state}']) for p in POPULATIONS]
        rows += [(key, state, t['label'].replace(f' in {state}', ''), t['feature'], t['band']) for key, t in EEG_TARGETS.items() if key.endswith(f'_{state}')]
    rows += [(key, 'both', t['label'], t['feature'], t['band']) for key, t in EEG_TARGETS.items() if key[-2:] not in ('_I', '_C')]
    return rows + [('switch', 'both', 'switch time (s)', 'switch_s', tuple(t / 1000 for t in targets.SWITCH_BAND_MS))]


TERMS = _loss_terms()
TERM_LOSSES = [f'loss_{key}' for key, *_ in TERMS]


def explain(f):
    """Adds three values per run and loss term: loss_<key> (they add up to 'loss'), off_<key> (distance from the target:
    a fraction of the target or of the nearest band edge, seconds for the switch time) and ok_<key> (1 or 0)."""
    f = dict(f)
    failed = ~np.isfinite(np.asarray(f['loss'], float))
    for key, state, _, feature, goal in TERMS:
        x = np.asarray(f[feature], float)
        if key in TARGET_RATES:
            off = np.abs(x - goal) / goal
            loss, ok = POPULATION_WEIGHTS[key[:2]] * (RATE_WEIGHTS[state] * off + RATE_WEIGHTS['squared'] * off ** 2), off <= RATE_OK
        else:
            if key == 'switch':
                loss = np.asarray(f['loss_switch'], float)      # already there, and right for shortened test runs too
                off = loss / SWITCH_WEIGHT
            else:
                low, high = goal
                off = np.maximum(0.0, np.maximum(low - x, x - high)) / np.where(x < low, low, high)
                loss = EEG_TARGETS[key]['weight'] * np.reshape([band_violation(v, goal) for v in x.ravel()], x.shape) ** 2
            ok = off == 0
        for name, value in (('loss', loss), ('off', off), ('ok', ok)):
            f[f'{name}_{key}'] = np.where(failed, np.nan, value)
    return f


def feature_rows(f):
    """The table as data. f: one number per feature from explain(), averaged over the seeds if there are several."""
    return [dict(key=key, state=state, name=label, target=goal, value=float(f[feature]), violation=float(f[f'off_{key}']),
                 violation_unit='s' if key == 'switch' else 'fraction', loss=float(f[f'loss_{key}']), share_ok=float(f[f'ok_{key}']))
            for key, state, label, feature, goal in TERMS]


def feature_table(f, n_runs=1):
    """The table as text. Value, violation and loss are means over the runs, so a mean can sit inside its band while some runs do
    not: that is what the last column is for."""
    rows, lines = feature_rows(f), []
    line = lambda *c: lines.append(f'  {c[0]:<26}{c[1]:>12}{c[2]:>10}{c[3]:>12}{c[4]:>9}{c[5]:>11}'.rstrip())
    line('', 'target', 'value', 'violation', 'loss', 'ok' if n_runs == 1 else 'seeds ok')
    for state, title in STATE_TITLES.items():
        mine = [r for r in rows if r['state'] == state]
        line(title, '', '', '', f"{sum(r['loss'] for r in mine):.1f}", '')
        for r in mine:
            goal = '{:g} to {:g}'.format(*r['target']) if isinstance(r['target'], tuple) else f"{r['target']:g}"
            if not np.isfinite(r['loss']):
                line('  ' + r['name'], goal, '-', '-', '-', '-')
                continue
            miss = '-' if r['violation'] == 0 else f"{r['violation']:.1f} s" if r['violation_unit'] == 's' else f"{100 * r['violation']:.0f}%"
            ok = ('yes' if r['share_ok'] else 'no') if n_runs == 1 else f"{round(r['share_ok'] * n_runs)}/{n_runs}"
            line('  ' + r['name'], goal, f"{r['value']:.2f}" if abs(r['value']) < 10 else f"{r['value']:.1f}", miss, f"{r['loss']:.2f}", ok)
    line('Total' if n_runs == 1 else f'Total (mean of {n_runs} seeds)', '', '', '', f"{sum(r['loss'] for r in rows):.1f}", '')
    return '\n'.join(lines)


def conductance_table(theta, theta_next=None):
    lines = ['  ' + f"{'':<26}" + ''.join(f'{label:>10}' for label in FREE_LABELS),
             '  ' + f"{'conductance, x published':<26}" + ''.join(f'{x:>10.2f}' for x in times_published(theta))]
    if theta_next is not None:
        change = 100 * (10 ** (np.asarray(theta_next, float) - np.asarray(theta, float)) - 1)
        lines.append('  ' + f"{'next step':<26}" + ''.join(f"{f'{c:+.0f}%':>10}" for c in change))
    return '\n'.join(lines)
