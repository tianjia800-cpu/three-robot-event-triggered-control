"""Reconstruct decision conditions on closed-loop histories, independent of the gate."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

from event_trigger import CACHED, HARD_TOL, HELD, ROOT
from goal_region import GOAL_RADIUS, SENSOR_NOISE, TOL, reference_turn, sim
from verify_ab import corners_residual
from verify_joint import check_joint_optima, physical_results


def conditions(z, table, noise, scene):
    start, goals, obstacles = scene
    truth, est, raw, act = (z[k] for k in ("state", "est", "raw", "action"))
    x = est[:-1]
    gp = sim.gp_predict(table[None], x[None, ..., 2])[0]
    terms = sim.qp_terms(x, goals, obstacles, gp)
    gate = np.linalg.norm(x[..., :2] - goals, axis=-1) <= GOAL_RADIUS
    mid = x[..., 2] + sim.DT * .5 * raw[..., 1]
    gp_mid = sim.gp_predict(table[None], mid[None])[0]
    offset = x[..., :2] - goals + sim.DT * gp_mid[..., :2]
    stride = sim.DT * np.stack((np.cos(mid), np.sin(mid)), axis=-1)
    pos, yaw = np.full_like(x[..., :2], .05), np.zeros_like(x[..., 2])
    measurement = truth[1:-1] + noise[:-1]
    pos[1:] = np.abs(x[1:, ..., :2] - measurement[..., :2]) + SENSOR_NOISE
    yaw[1:] = np.abs(sim.wrap(x[1:, ..., 2] - measurement[..., 2])) + SENSOR_NOISE
    width = pos + sim.DT * (sim.BETA * gp_mid[..., 3] + sim.EST_RATE_BOUND
                            + 2 * np.sin(.5 * np.minimum(np.pi, yaw)))[..., None]
    knot_values = np.stack([corners_residual(offset, stride, width, np.full_like(yaw, v))
                            for v in sim.VS], axis=-1)
    return terms, gate, knot_values, gp


def hard_gaps(terms, speeds):
    return (terms[..., 0]*speeds + np.sum(terms[..., 7:10]*speeds[..., None, :], axis=-1)
            - terms[..., 1])


def soft_gaps(terms, gate, values, speeds):
    slopes = np.diff(values, axis=-1) / np.diff(sim.VS)
    # The convex interpolant equals the upper envelope of its four lines.
    region = np.max(values[..., :-1] + slopes * (speeds[..., None] - sim.VS[:-1]), axis=-1)
    return np.where(gate, region, terms[..., 2] * speeds + terms[..., 3])


def decision_masks(terms, gate, values, z):
    raw, speed = z["raw"][..., 0], z["action"][..., 0]
    old = np.concatenate((speed[:1], speed[:-1]), axis=0)
    raw_hard = sim.violates_bounds(raw, *sim.speed_bounds(terms, raw))
    raw_soft = soft_gaps(terms, gate, values, raw) > TOL
    old_hard = (hard_gaps(terms, old) < -HARD_TOL) | (np.abs(old) > 1.)
    old_soft = soft_gaps(terms, gate, values, old) > TOL
    hold = ~(old_hard | old_soft).any(axis=-1)
    hold[0] = False
    return raw_hard, raw_soft, hold


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def audit_history(z, gate, cert, terms, values, config, policy):
    status = z["team_status"]
    speed = z["action"][..., 0]
    raw = z["raw"][..., 0]
    held, cached = status == HELD, status == CACHED
    if policy == "D":
        np.testing.assert_array_equal(held, cert & gate.all(-1))
    else:
        assert not (held | cached).any()
    np.testing.assert_array_equal(speed[1:][held[1:]], speed[:-1][held[1:]])
    reused = held | cached
    gaps = hard_gaps(terms, speed)
    soft = soft_gaps(terms, gate, values, speed)
    if reused.any():
        assert gate[reused].all()
        assert (gaps[reused] >= -HARD_TOL-3e-12).all()
        assert (soft[reused] <= TOL+3e-12).all()
        assert (np.abs(speed[reused]) <= 1.).all()
    # Reconstruct the last distinct consecutive team commands in temporal order.
    # No position, sensor sample, or command from a future step enters this check.
    bank = []
    mixed_count = 0
    for k, cmd in enumerate(speed):
        if cached[k]:
            past = np.asarray(bank)
            assert len(past) > 0 and np.all(np.any(past == cmd, axis=0))
            whole = (past == cmd).all(axis=-1).any()
            if not config["mix_components"]:
                assert whole
            mixed_count += int(not whole)
        if not bank or not np.array_equal(bank[-1], cmd):
            bank.append(cmd.copy())
            if len(bank) > config["cache_size"]:
                bank.pop(0)
    slopes = np.diff(values, axis=-1)/np.diff(sim.VS)
    intercepts = values[..., :-1] - slopes*sim.VS[:-1]
    slopes[~gate] = terms[..., 2][~gate, None]
    intercepts[~gate] = terms[..., 3][~gate, None]
    matrix = terms[..., 7:10].copy()
    matrix[:, np.arange(3), np.arange(3)] += terms[..., 0]
    opt = check_joint_optima(raw, speed, matrix, terms[..., 1], gate, slopes, intercepts,
                             np.where(reused, 0, status))
    return dict(hard_violations_at_1e_minus_7=int((gaps < -1e-7).sum()),
                max_hard_violation=float(max(0., -gaps.min())), cached_recombinations=mixed_count,
                skip_certificate_failures=0, **opt)


def trial_stats(z, table, noise, scene, config, policy):
    terms, gate, values, gp = conditions(z, table, noise, scene)
    state, est, raw, action = (z[k] for k in ("state", "est", "raw", "action"))
    np.testing.assert_array_equal(state[0], scene[0])
    np.testing.assert_array_equal(est[0], scene[0]+sim.initial_error(3))
    np.testing.assert_array_equal(raw[..., 0], sim.ACTIONS[z["actor"], 0])
    np.testing.assert_array_equal(raw[..., 1], reference_turn(sim.observe(est[:-1], scene[1], scene[2])[..., :2]))
    np.testing.assert_array_equal(action[..., 1], raw[..., 1])
    predicted = sim.integrate(state[:-1], action)
    predicted[..., 2] = sim.wrap(predicted[..., 2])
    np.testing.assert_allclose(state[1:], predicted, atol=1e-11, rtol=0)
    np.testing.assert_allclose(est[1:], sim.observer_update(est[:-1], action, state[1:], gp, noise),
                               atol=1e-11, rtol=0)
    rh, rs, cert = decision_masks(terms, gate, values, z)
    s = z["team_status"]
    assert np.isin(s, range(7)).all()
    held, cached, direct = s == HELD, s == CACHED, s == 0
    solve = (s >= 1) & (s <= 4)
    raw_need = (rh | rs).any(-1)
    np.testing.assert_array_equal(z["qp"], (rh | rs) & ~(held | cached)[:, None])
    np.testing.assert_array_equal(z["qp"].any(-1), solve)
    np.testing.assert_array_equal(z["failed"], np.broadcast_to((s == 4)[:, None], raw.shape[:-1]))
    np.testing.assert_array_equal(action[direct], raw[direct])
    stat = audit_history(z, gate, cert, terms, values, config, policy)
    phys, _, _ = physical_results(state, action, scene[1])
    stat.update({k: phys[k] for k in ("team_at_end", "team_exits","car_exits", "tail_s", "first_team_s",
                                      "terminal_mean_error_m", "min_pair_m", "below_1m")})
    changed = np.r_[True, np.any(np.abs(np.diff(action[..., 0], axis=0)) > 1e-6, axis=-1)]
    ends = np.diff(np.r_[False, held, False].astype(np.int8))
    runs = np.flatnonzero(ends == -1) - np.flatnonzero(ends == 1)
    stat["longest_hold_steps"] = int(runs.max(initial=0))
    masks = dict(request=solve | cached, qp=solve, numerical=(s >= 2) & (s <= 4), second_solver=s == 3,
                 empty=s == 4, raw=direct, held=held, cached=cached, refresh=~held, changed=changed,
                 raw_would_trigger=raw_need, raw_hard_only=rh.any(-1)&~rs.any(-1),
                 raw_soft_only=rs.any(-1)&~rh.any(-1), raw_both=rh.any(-1)&rs.any(-1),
                 bypass_of_raw_qp=(held|cached)&raw_need)
    all_in = gate.all(axis=-1)
    phase = []
    for label, mask in (("all", np.ones(len(s), bool)), ("approach", ~all_in), ("in_goal", all_in)):
        counts = {k: int((v & mask).sum()) for k, v in masks.items()}
        phase.append(dict(phase=label, steps=int(mask.sum()), **counts))
    stat.update({k:v for k,v in phase[0].items() if k != "phase"})
    return stat, phase


def summarize(rows):
    means = ("tail_s","terminal_mean_error_m")
    maximum = ("max_hard_violation","max_scaled_primal","max_relative_stationarity","first_team_s",
               "longest_hold_steps")
    skip = {"sample","method","seed","replica","min_pair_m",*means,*maximum}
    totals = {k:sum(r[k] for r in rows) for k in rows[0] if k not in skip}
    totals.update({"mean_"+k:float(np.mean([r[k] for r in rows])) for k in means})
    totals.update({k:max((r[k] for r in rows if r[k] is not None),default=None) for k in maximum})
    totals["min_pair_m"] = min(r["min_pair_m"] for r in rows)
    return totals


def analyze(out):
    from run_ab import paired_draws
    cfg = json.loads((out/"config.json").read_text(encoding="utf8"))
    seeds, blocks, steps = cfg["seeds"], cfg["blocks"], cfg["steps"]
    _, noise = paired_draws(seeds, sum(len(b) for b in blocks.values()), steps, 3)
    scene = sim.scene("three_clear")
    with np.load(ROOT/"reference/baseline/source_data/gp.npz") as f:
        tables = dict(zip(f["seeds"], f["table"]))
    rows, phases, summary, pair_rows = [], [], {}, []
    for sample, replicas in blocks.items():
        summary[sample] = {}
        archives = {}
        for method in ("C","D"):
            with np.load(out/sample/(method+".npz"), allow_pickle=False) as f:
                z = dict(f)
            assert all(np.isfinite(arr).all() for arr in z.values())
            archives[method] = z
            subset = []
            for i, seed in enumerate(seeds):
                for j, replica in enumerate(replicas):
                    trace = {k:v[:,i,j] for k,v in z.items()}
                    stat, parts = trial_stats(trace, tables[seed], noise[:,i,replica-1], scene, cfg, method)
                    key = dict(sample=sample, method=method, seed=seed, replica=replica)
                    row = {**key, **stat}
                    subset.append(row)
                    phases.extend([{**key, **part} for part in parts])
            rows.extend(subset)
            s = summarize(subset)
            times = cfg["timings_s"][sample][method]
            s.update(trials=len(subset), wall_s_median=float(np.median(times)), timing_passes=len(times))
            summary[sample][method] = s
        # Compare every prefix up to the first estimated simultaneous entry.
        c, d = archives["C"], archives["D"]
        for i, seed in enumerate(seeds):
            for j, replica in enumerate(replicas):
                gate = (np.linalg.norm(c["est"][:-1,i,j,:,:2] - scene[1], axis=-1) <= GOAL_RADIUS).all(-1)
                arrivals = np.flatnonzero(gate)
                k = int(arrivals[0]) if len(arrivals) else steps
                for name in ("action","raw","actor","team_status"):
                    np.testing.assert_allclose(c[name][:k,i,j], d[name][:k,i,j], atol=1e-10, rtol=0)
                for name in ("state","est"):
                    np.testing.assert_allclose(c[name][:k+1,i,j], d[name][:k+1,i,j], atol=1e-10, rtol=0)
                pair = [r for r in rows if (r["sample"],r["seed"],r["replica"]) == (sample,seed,replica)]
                left, right = pair
                keys = ("request","qp","numerical","refresh","changed","car_exits","team_at_end","tail_s","min_pair_m")
                item = dict(sample=sample,seed=seed,replica=replica, matched_prefix_steps=k)
                for name in keys:
                    item["C_"+name], item["D_"+name] = left[name],right[name]
                pair_rows.append(item)
        pr = [r for r in pair_rows if r["sample"] == sample]
        summary[sample]["paired"] = {
            "fewer_event_trials":sum(r["D_request"]<r["C_request"] for r in pr),
            "fewer_qp_trials":sum(r["D_qp"]<r["C_qp"] for r in pr),
            "fewer_speed_changes_trials":sum(r["D_changed"]<r["C_changed"] for r in pr),
            "earliest_prefix_steps":min(r["matched_prefix_steps"] for r in pr)}
    write_rows(out/"per_trial.csv", rows)
    write_rows(out/"by_phase.csv", phases)
    write_rows(out/"paired.csv", pair_rows)
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n",encoding="utf8")
    return summary


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results",type=Path)
    print(json.dumps(analyze(parser.parse_args().results),indent=2))
