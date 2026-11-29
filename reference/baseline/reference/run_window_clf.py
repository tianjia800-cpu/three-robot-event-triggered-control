"""Frozen final actors, paired closed-loop comparison of the original and window CLFs."""
import argparse
import csv
import json
import platform
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch

import simulation as sim
from check_results import exact_flow, metrics
from learner import Learner
from window_clf import WindowCLF, forecast_step, target_value, terminal_row


ROOT = Path(__file__).resolve().parent
GOAL_TOL = 0.20  # Reporting only, metres.


def paired_draws(seeds, replicas, steps, agents):
    uniforms = np.empty((steps, len(seeds), replicas, agents, 1))
    noise = np.empty((steps, len(seeds), replicas, agents, 3))
    for i, seed in enumerate(seeds):
        for j in range(replicas):
            policy_rng, sensor_rng = [
                np.random.default_rng(s) for s in
                np.random.SeedSequence([20261127, seed, j]).spawn(2)
            ]
            uniforms[:, i, j] = policy_rng.random((steps, agents, 1))
            noise[:, i, j] = sensor_rng.uniform(-.002, .002, (steps, agents, 3))
    return uniforms, noise


def rollout(actor, tables, scene, uniforms, noise, horizon, recovery_rule):
    start, goals, obstacles = scene
    steps, seed_count, replicas, agents, _ = uniforms.shape
    shape = (steps, seed_count, replicas, agents)
    initial = np.broadcast_to(start, (*shape[1:], 3)).copy()
    true = initial
    estimate = true + sim.initial_error(agents)
    local = sim.observe(estimate, goals, obstacles)
    history = np.concatenate((local, local, np.zeros((*local.shape[:-1], 2), np.float32)), axis=-1)
    actor.distribution(history)  # Exclude first-call setup from both methods' times.
    window = WindowCLF(recovery_rule) if horizon > 1 else None
    trace = {
        'state': np.empty((steps + 1, *shape[1:], 3)),
        'est': np.empty((steps + 1, *shape[1:], 3)),
        'raw': np.empty((*shape, 2)), 'action': np.empty((*shape, 2)),
        'qp': np.empty(shape, bool), 'failed': np.empty(shape, bool),
        'clf_row': np.empty((*shape, 2)),
    }
    if window is not None:
        trace.update(target=np.empty(shape), recovery=np.empty(shape, bool),
                     use_window=np.empty(shape, bool))
    trace['state'][0], trace['est'][0] = true, estimate
    deadline = 0
    total_ns = 0
    control_ns = 0
    for t in range(steps):
        started = perf_counter_ns()
        probs = actor.distribution(history)
        ids = np.minimum((uniforms[t] > np.cumsum(probs, axis=-1)).sum(axis=-1), len(sim.ACTIONS) - 1)
        raw = sim.ACTIONS[ids]
        control_start = perf_counter_ns()
        gp = sim.gp_predict(tables, estimate[..., 2])
        terms = sim.qp_terms(estimate, goals, obstacles, gp)
        if window is not None:
            if t == deadline:
                deadline = min(t + horizon, steps)
                window.begin(estimate, goals, deadline - t)
            terms, use_window = window.rows(
                deadline - t, estimate, raw, goals, obstacles, tables, gp, terms)
        action, called, failed = sim.apply_filter(terms, raw, 2)
        control_end = perf_counter_ns()
        true = sim.integrate(true, action)
        true[..., 2] = sim.wrap(true[..., 2])
        estimate = sim.observer_update(estimate, action, true, gp, noise[t])
        next_local = sim.observe(estimate, goals, obstacles)
        history = np.concatenate((next_local, local, action.astype(np.float32)), axis=-1)
        local = next_local
        total_ns += perf_counter_ns() - started
        control_ns += control_end - control_start
        trace['state'][t+1], trace['est'][t+1] = true, estimate
        trace['raw'][t], trace['action'][t] = raw, action
        trace['qp'][t], trace['failed'][t] = called, failed
        trace['clf_row'][t] = terms[..., 2:4]
        if window is not None:
            trace['target'][t], trace['recovery'][t] = window.target, window.recovery
            trace['use_window'][t] = use_window
    return trace, total_ns * 1e-9, control_ns * 1e-9


def check_and_measure(z, gp_table, scene, seed, replica, horizon, primary, recovery_rule):
    _, goals, obstacles = scene
    state, estimate, raw, action = (z[k] for k in ('state', 'est', 'raw', 'action'))
    called, failed = z['qp'], z['failed']
    steps = len(raw)
    gp = sim.gp_predict(gp_table[None], estimate[None, :-1, :, 2])[0]
    terms = sim.qp_terms(estimate[:-1], goals, obstacles, gp)
    original_rows = terms[..., 2:4].copy()
    raw_v = raw[..., 0]
    hard_bad = sim.violates_bounds(raw_v, *sim.speed_bounds(terms, raw_v))
    if np.any(hard_bad & ~called):
        raise AssertionError("A raw action violating the original hard bounds bypassed its QP.")
    if horizon == 1:
        np.testing.assert_array_equal(original_rows, z['clf_row'])
    else:
        catchup = z['recovery'] & (recovery_rule == 'catchup')
        use_original = ~(z['use_window'] | catchup)
        np.testing.assert_array_equal(original_rows[use_original], z['clf_row'][use_original])
        if catchup.any():
            next_est, stride = forecast_step(estimate[:-1], raw, gp)
            offset = next_est[..., :2] - goals - stride * raw[..., :1]
            radius = sim.DT * (sim.BETA * gp[..., 3] + sim.EST_RATE_BOUND)
            c, d = terminal_row(offset, stride, radius, z['target'])
            np.testing.assert_allclose(np.stack((c, d), axis=-1)[catchup],
                                       z['clf_row'][catchup], rtol=0, atol=1e-9)
    terms[..., 2:4] = z['clf_row']
    action_check, called_check, failed_check = sim.apply_filter(terms, raw, 2)
    np.testing.assert_array_equal(called, called_check)
    np.testing.assert_array_equal(failed, failed_check)
    np.testing.assert_allclose(action, action_check, atol=1e-10, rtol=0)
    executed_v = action[..., 0]
    joint_bad = sim.violates_bounds(executed_v, *sim.speed_bounds(terms, executed_v))
    next_state = sim.integrate(state[:-1], action)
    next_state[..., 2] = sim.wrap(next_state[..., 2])
    np.testing.assert_allclose(next_state, state[1:], atol=1e-10, rtol=0)
    pair, h, V, _ = metrics(state, goals, obstacles)
    fine_min = pair.min()
    for k in range(1, 11):
        fine = exact_flow(state[:-1], action, sim.DT * k / 10)
        fine_min = min(fine_min, metrics(fine, goals, obstacles)[0].min())
    errors = np.sqrt(V[-1])
    row = dict(
        horizon=horizon, recovery_rule=recovery_rule, seed=seed, replica=replica, checks=called.size,
        qp_calls=int(called.sum()), qp_failures=int(failed.sum()),
        hard_hits=int(hard_bad.sum()), hard_hits_missed=int((hard_bad & ~called).sum()),
        executed_joint_row_violations=int(joint_bad.sum()),
        mean_final_error=float(errors.mean()), max_final_error=float(errors.max()),
        min_pair_m=float(fine_min), min_aggregate_h=float(h.min()),
        negative_h_samples=int((h < -1e-9).sum()),
        final_cars_within_20cm=int((errors <= GOAL_TOL).sum()),
        all_final_within_20cm=int(np.all(errors <= GOAL_TOL)),
    )
    # Common physical-progress measure for every method at identical primary-H deadlines.
    starts = np.arange(0, steps, primary)
    ends = np.minimum(starts + primary, steps)
    targets_true = target_value(np.sqrt(V[starts]), (ends - starts)[:, None])
    row['true_windows'] = int(targets_true.size)
    row['true_progress_hits'] = int((V[ends] <= targets_true + 1e-10).sum())
    if horizon > 1:
        starts = np.arange(0, steps, horizon)
        ends = np.minimum(starts + horizon, steps)
        est_v = sim.goal_value(estimate[..., :2], goals)
        old_targets = z['target'][starts]
        met = est_v[ends] <= old_targets + 1e-10
        recovery = z['recovery'][starts]
        fresh = target_value(np.sqrt(est_v[starts]), (ends - starts)[:, None])
        np.testing.assert_allclose(old_targets[~recovery], fresh[~recovery], atol=1e-10, rtol=0)
        np.testing.assert_array_equal(recovery[1:], ~met[:-1])
        np.testing.assert_array_equal(old_targets[1:][recovery[1:]], old_targets[:-1][recovery[1:]])
        if np.any(z['use_window'] & z['recovery']):
            raise AssertionError("Window used during recovery.")
        row.update(window_used=int(z['use_window'].sum()), recovery_checks=int(z['recovery'].sum()),
                   new_targets=int((~recovery).sum()), new_targets_met=int((met & ~recovery).sum()),
                   recovery_windows=int(recovery.sum()), recovery_windows_met=int((met & recovery).sum()))
    return row


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows, timings):
    def total(key):
        return sum(r[key] for r in rows)

    checks = total('checks')
    row = dict(
        horizon=rows[0]['horizon'], recovery_rule=rows[0]['recovery_rule'], runs=len(rows), checks=checks,
        qp_calls=total('qp_calls'), qp_pct=100*total('qp_calls')/checks,
        qp_failures=total('qp_failures'), hard_hits_missed=total('hard_hits_missed'),
        executed_joint_row_violations=total('executed_joint_row_violations'),
        mean_final_error_m=float(np.mean([r['mean_final_error'] for r in rows])),
        mean_max_final_error_m=float(np.mean([r['max_final_error'] for r in rows])),
        min_pair_m=min(r['min_pair_m'] for r in rows), min_aggregate_h=min(r['min_aggregate_h'] for r in rows),
        negative_h_samples=total('negative_h_samples'), final_cars_within_20cm=total('final_cars_within_20cm'),
        all_final_within_20cm=total('all_final_within_20cm'),
        true_progress_pct=100*total('true_progress_hits')/total('true_windows'),
        loop_seconds=float(np.median([t['loop_seconds'] for t in timings])),
        controller_seconds=float(np.median([t['controller_seconds'] for t in timings])),
    )
    if 'new_targets' in rows[0]:
        row.update(window_used_pct=100*total('window_used')/checks, recovery_pct=100*total('recovery_checks')/checks,
                   new_targets=total('new_targets'), new_targets_met=total('new_targets_met'),
                   recovery_windows=total('recovery_windows'), recovery_windows_met=total('recovery_windows_met'))
    return row


def run(args):
    horizons = list(dict.fromkeys([1, args.primary, *args.horizons]))
    if args.primary < 2 or min(horizons) < 1 or min(args.replicas, args.steps, args.timing_repeats) < 1:
        raise ValueError("Lengths and replicate counts must be positive, primary horizon >=2.")
    cases = [(h, 'original') for h in horizons] + [(args.primary, 'catchup')]
    base = ROOT / 'base_paper'
    cfg = json.loads((base/'config.json').read_text(encoding='utf-8'))
    indexes = [i for i, mode in enumerate(cfg['modes']) if mode == 'event']
    seeds = [cfg['seeds'][i] for i in indexes]
    if len(seeds) != len(set(seeds)) or cfg['stage'] != 'three_clear' or cfg['dt'] != sim.DT:
        raise ValueError("Expected one final event actor per seed in the original three-car scenario.")
    torch.set_num_threads(1)
    actor = Learner(seeds, [2]*len(seeds), torch.device('cpu'))
    actor.load_indices(base/'networks.pt', indexes, actor_only=True)
    actor.actor.eval().requires_grad_(False)
    with np.load(base/'gp.npz') as bank:
        by_seed = dict(zip(bank['seeds'], bank['table']))
        tables = np.stack([by_seed[s] for s in seeds])
    scene = sim.scene(cfg['stage'])
    uniforms, noise = paired_draws(seeds, args.replicas, args.steps, len(scene[0]))
    out = args.out or (ROOT/'window_clf_runs'/datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    out.mkdir(parents=True, exist_ok=False)
    config = dict(seeds=seeds, weight_rows=indexes, replicas=args.replicas, steps=args.steps,
                  dt=sim.DT, horizons=horizons, primary=args.primary, timing_repeats=args.timing_repeats,
                  recovery_comparison='One extra case at primary H pursues the same overdue target in a single step.',
                  scene=cfg['stage'], original_clf_gain=sim.CLF_RATE, goal_reporting_tolerance_m=GOAL_TOL,
                  rng_entropy_prefix=20261127, torch=str(torch.__version__), numpy=np.__version__,
                  python=platform.python_version(), device='CPU', torch_threads=torch.get_num_threads())
    (out/'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    measurements, timings = [], []
    for repeat in range(args.timing_repeats):
        offset = repeat % len(cases)
        for horizon, rule in cases[offset:] + cases[:offset]:
            z, elapsed, control = rollout(actor, tables, scene, uniforms, noise, horizon, rule)
            timings.append(dict(repeat=repeat+1, horizon=horizon, recovery_rule=rule,
                                loop_seconds=elapsed, controller_seconds=control))
            label = f'H{horizon}' if rule == 'original' else f'H{horizon}_catchup'
            path = out/f'{label}_traces.npz'
            if repeat == 0:
                for i, seed in enumerate(seeds):
                    for j in range(args.replicas):
                        run_trace = {name: val[:, i, j] for name, val in z.items()}
                        measurements.append(check_and_measure(run_trace, tables[i], scene, seed, j+1,
                                                              horizon, args.primary, rule))
                np.savez_compressed(path, **z)
            else:
                with np.load(path) as previous:
                    for name in ('state', 'action', 'qp', 'failed'):
                        np.testing.assert_array_equal(z[name], previous[name])
            print(f'pass={repeat+1} {label} QP={z["qp"].sum()}/{z["qp"].size} loop={elapsed:.3f}s', flush=True)
    summary = [summarize([m for m in measurements if (m['horizon'], m['recovery_rule']) == case],
                         [t for t in timings if (t['horizon'], t['recovery_rule']) == case]) for case in cases]
    write_csv(out/'per_run.csv', measurements)
    write_csv(out/'timing.csv', timings)
    write_csv(out/'comparison.csv', summary)
    print(out.resolve(), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=int, default=10, help='Main window and common progress-measure interval.')
    parser.add_argument('--horizons', type=int, nargs='*', default=[5, 20], help='Additional comparison windows.')
    parser.add_argument('--replicas', type=int, default=3, help='Independent evaluation streams per frozen actor.')
    parser.add_argument('--steps', type=int, default=1000)
    parser.add_argument('--timing-repeats', type=int, default=3)
    parser.add_argument('--out', type=Path, help='New output directory; defaults to a dated directory next to the script.')
    run(parser.parse_args())
