"""Reconstruct performance, event decisions and constraint residuals from saved actions."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, lsq_linear

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "baseline"
sys.path.insert(0, str(BASE))
from goal_region import GOAL_RADIUS, TOL, current_pose_margin, prediction_box, reference_turn, sim
from verify_ab import SUBSTEPS, corners_residual, exact_flow, paired_draws, time_in_zone

CAR1, CAR2 = np.triu_indices(3, 1)
PAIR_NAMES = ("1-2", "1-3", "2-3")
FINE_DT = sim.DT / SUBSTEPS


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def fine_xy(states, actions):
    """Keep the actual simulator nodes and interpolate nine points under each held input."""
    path = np.empty((len(actions) * SUBSTEPS + 1, 3, 2))
    path[::SUBSTEPS] = states[..., :2]
    for j in range(1, SUBSTEPS):
        path[j::SUBSTEPS] = exact_flow(states[:-1], actions, j * FINE_DT)[..., :2]
    return path


def physical_results(states, actions, goals):
    xy = fine_xy(states, actions)
    distance = np.linalg.norm(xy - goals, axis=-1)
    inside = distance <= GOAL_RADIUS
    together = inside.all(axis=-1)
    longest, tail, total = time_in_zone(together, FINE_DT)
    pairs = np.linalg.norm(xy[:, CAR1] - xy[:, CAR2], axis=-1)
    t, pair = np.unravel_index(pairs.argmin(), pairs.shape)
    close = pairs.min(axis=-1) < sim.XI
    barrier = sim.safety_value(xy)
    hits = np.flatnonzero(together)
    stats = dict(
        car_exits=int(np.sum(inside[:-1] & ~inside[1:])),
        car_inside_seconds=float(np.sum(inside[:-1] & inside[1:]) * FINE_DT),
        team_exits=int(np.sum(together[:-1] & ~together[1:])), team_ever=int(bool(len(hits))),
        team_at_end=int(together[-1]), team_end_at_least_1s=int(tail >= 1.0 - 1e-10),
        first_team_s=float(hits[0] * FINE_DT) if len(hits) else None,
        longest_s=longest, tail_s=tail, total_s=total,
        terminal_mean_error_m=float(distance[-1].mean()), terminal_max_error_m=float(distance[-1].max()),
        min_pair_m=float(pairs[t, pair]), closest_pair=PAIR_NAMES[pair], closest_time_s=float(t * FINE_DT),
        below_1m=int(close.any()), time_below_1m_s=float(np.sum(close[:-1] & close[1:]) * FINE_DT),
        terminal_and_all_pairs_safe=int(together[-1] and not close.any()),
        min_true_aggregate_h=float(barrier.min()), min_true_h_at_closest=float(barrier[t].min()))
    for j, pair in enumerate(PAIR_NAMES):
        stats["min_pair_" + pair.replace("-", "") + "_m"] = float(pairs[:, j].min())
        stats["at_closest_" + pair.replace("-", "") + "_m"] = float(pairs[t, j])
    return stats, inside, distance


def check_joint_optima(raw, speed, matrix, floor, gate, slopes, intercepts, status):
    """Recover minimal slacks and check stationarity via a bounded least-squares dual fit."""
    weight = np.sqrt(sim.SLACK_WEIGHT)
    slack = np.maximum(0., (slopes * speed[..., None] + intercepts).max(axis=-1))
    worst_primal, worst_stationarity = 0., 0.
    axes = np.eye(6)
    for k in np.flatnonzero(status):
        if status[k] == 4:
            cert = linprog(np.zeros(3), A_ub=-matrix[k], b_ub=-floor[k],
                           bounds=[(-1., 1.)] * 3, method="highs")
            if cert.status != 2:
                raise ValueError("An empty hard subsystem could not be confirmed")
            continue
        # The three slack coordinates are scaled by the square root of the penalty.
        hard = np.column_stack((matrix[k], np.zeros((3, 3))))
        normals = [axes[:3], -axes[:3], axes[3:], hard]
        rhs = [-np.ones(3), -np.ones(3), np.zeros(3), floor[k]]
        for i in range(3):
            faces = 4 if gate[k, i] else 1
            block = np.zeros((faces, 6))
            block[:, i] = -slopes[k, i, :faces]
            block[:, 3 + i] = 1 / weight
            normals.append(block)
            rhs.append(intercepts[k, i, :faces])
        normals = np.vstack(normals)
        scales = np.maximum(np.linalg.norm(normals, axis=1), 1e-12)
        z = np.r_[speed[k], weight * slack[k]]
        gaps = (normals @ z - np.concatenate(rhs)) / scales
        worst_primal = max(worst_primal, -gaps.min())
        gradient = z - np.r_[raw[k], np.zeros(3)]
        active = gaps <= 3e-7
        residual = np.linalg.norm(gradient)
        if active.any() and residual > 1e-12:
            basis = (normals[active] / scales[active, None]).T
            fit = lsq_linear(basis, gradient, bounds=(0., np.inf), method="bvls", tol=1e-12)
            residual = np.linalg.norm(basis @ fit.x - gradient)
        worst_stationarity = max(worst_stationarity, residual / (1 + np.linalg.norm(gradient)))
    if worst_primal > 3e-8 or worst_stationarity > 3e-6:
        raise ValueError(f"Joint optimality residuals {worst_primal:g}, {worst_stationarity:g}")
    return dict(max_scaled_primal=float(worst_primal), max_relative_stationarity=float(worst_stationarity))


def audit_trial(group, z, table, noise, scene):
    start, goals, obstacles = scene
    state, est, action, raw = (z[k] for k in ("state", "est", "action", "raw"))
    called, failed = z["qp"], z["failed"]
    vr, v = raw[..., 0], action[..., 0]
    x = est[:-1]
    np.testing.assert_array_equal(state[0], start)
    np.testing.assert_array_equal(est[0], start + sim.initial_error(len(start)))
    np.testing.assert_array_equal(vr, sim.ACTIONS[z["actor"], 0])
    np.testing.assert_array_equal(raw[..., 1], reference_turn(sim.observe(x, goals, obstacles)[..., :2]))
    np.testing.assert_array_equal(action[..., 1], raw[..., 1])
    assert np.max(np.abs(v)) <= 1. + TOL

    gp = sim.gp_predict(table[None], x[None, ..., 2])[0]
    model = sim.integrate(state[:-1], action)
    model[..., 2] = sim.wrap(model[..., 2])
    np.testing.assert_allclose(model, state[1:], atol=1e-11, rtol=0)
    observer = sim.observer_update(x, action, state[1:], gp, noise)
    np.testing.assert_allclose(observer, est[1:], atol=1e-11, rtol=0)

    terms = sim.qp_terms(x, goals, obstacles, gp)
    lo, hi, empty = sim.speed_bounds(terms, vr)
    hard_trigger = sim.violates_bounds(vr, lo, hi, empty)
    matrix = terms[..., 7:10].copy()
    diag = np.arange(3)
    matrix[:, diag, diag] += terms[..., 0]
    floor = terms[..., 1]
    gaps = (matrix @ v[..., None])[..., 0] - floor
    c, d = terms[..., 2], terms[..., 3]
    soft_trigger = c * vr + d > TOL
    gate = np.linalg.norm(x[..., :2] - goals, axis=-1) <= GOAL_RADIUS
    mid = x[..., 2] + 0.5 * sim.DT * raw[..., 1]
    gp_mid = sim.gp_predict(table[None], mid[None])[0]
    pos, yaw = np.full_like(x[..., :2], .05), np.zeros_like(x[..., 2])
    pos[1:], yaw[1:] = current_pose_margin(x[1:], state[1:-1] + noise[:-1])
    offset, stride, width = prediction_box(x, goals, raw[..., 1], gp_mid, pos, yaw)
    if group != "A":
        box_raw = corners_residual(offset, stride, width, vr)
        soft_trigger = np.where(gate, box_raw > TOL, soft_trigger)
    np.testing.assert_array_equal(called, hard_trigger | soft_trigger)
    changed = np.abs(v - vr) > 1e-6
    requested = called.any(axis=-1)
    stats, inside, distance = physical_results(state, action, goals)
    closest_step = min(round(stats["closest_time_s"] / FINE_DT) // SUBSTEPS, len(action) - 1)
    stats.update(car_triggers=int(called.sum()), team_triggers=int(requested.sum()),
                 changed_car_actions=int(changed.sum()), changed_unflagged=int((changed & ~called).sum()),
                 fallback_car_steps=int(failed.sum()), fallback_team_steps=int(failed.any(axis=-1).sum()),
                 aggregate_rows_violated=int((gaps < -TOL).sum()),
                 aggregate_violations_at_1e_minus_7=int((gaps < -1e-7).sum()), min_aggregate_row_gap=float(gaps.min()),
                 true_aggregate_h_ever_negative=int(stats["min_true_aggregate_h"] < 0),
                 closest_decision_s=float(closest_step * sim.DT),
                 min_row_gap_at_closest_decision=float(gaps[closest_step].min()))
    exits, checks = [], {}
    if group != "C":
        np.testing.assert_array_equal(failed, called & empty)
        return stats, exits, checks

    status = z["team_status"]
    assert np.isin(status, np.arange(5)).all()
    np.testing.assert_array_equal(status != 0, requested)
    np.testing.assert_array_equal(failed, np.broadcast_to((status == 4)[:, None], failed.shape))
    np.testing.assert_array_equal(action[~requested], raw[~requested])
    assert np.all(v[failed] == 0.)
    values = np.stack([corners_residual(offset, stride, width, np.full_like(v, u)) for u in sim.VS], axis=-1)
    slopes = np.diff(values, axis=-1) / np.diff(sim.VS)
    intercepts = values[..., :-1] - slopes * sim.VS[:-1]
    slopes[~gate] = c[~gate, None]
    intercepts[~gate] = d[~gate, None]
    checks = check_joint_optima(vr, v, matrix, floor, gate, slopes, intercepts, status)
    checks["status_counts"] = np.bincount(status, minlength=5).tolist()

    after = corners_residual(offset, stride, width, v)
    for tick, car in zip(*np.nonzero(inside[:-1] & ~inside[1:])):
        k = tick // SUBSTEPS
        returns = np.flatnonzero(inside[tick + 1:, car])
        back = int(tick + 1 + returns[0]) if len(returns) else None
        peak = distance[tick + 1:back + 1 if back is not None else None, car].max()
        first_team = stats["first_team_s"]
        exits.append(dict(car=int(car + 1), step=int(k), first_outside_s=float((tick + 1) * FINE_DT),
                          return_s=float(back * FINE_DT) if back is not None else None,
                          max_distance_m=float(peak), estimated_in_at_decision=int(gate[k, car]),
                          this_car_triggered=int(called[k, car]), team_status=int(status[k]),
                          speed_raw_mps=float(vr[k, car]), speed_applied_mps=float(v[k, car]),
                          exact_box_residual=float(after[k, car]),
                          before_first_team_entry=int(first_team is not None and (tick+1)*FINE_DT < first_team)))
    return stats, exits, checks


def summarize(rows, seconds):
    summed = ("car_exits", "car_inside_seconds", "team_exits", "team_ever", "team_at_end", "team_end_at_least_1s",
              "below_1m", "terminal_and_all_pairs_safe", "car_triggers", "team_triggers", "changed_car_actions",
              "changed_unflagged", "fallback_car_steps", "fallback_team_steps", "aggregate_rows_violated",
              "aggregate_violations_at_1e_minus_7", "true_aggregate_h_ever_negative")
    means = ("longest_s", "tail_s", "total_s", "terminal_mean_error_m", "terminal_max_error_m", "time_below_1m_s")
    minima = ("min_pair_m", "min_pair_12_m", "min_pair_13_m", "min_pair_23_m",
              "min_true_aggregate_h", "min_aggregate_row_gap")
    s = {key: sum(r[key] for r in rows) for key in summed}
    s.update({"mean_" + key: float(np.mean([r[key] for r in rows])) for key in means})
    s.update({key: min(r[key] for r in rows) for key in minima})
    s.update(trials=len(rows), min_tail_s=min(r["tail_s"] for r in rows), max_tail_s=max(r["tail_s"] for r in rows),
             median_batch_s=float(np.median(seconds)),
             exits_per_100_car_seconds=100 * s["car_exits"] / s["car_inside_seconds"])
    closest = min(rows, key=lambda r: r["min_pair_m"])
    s["closest"] = {k: closest[k] for k in ("seed", "replica", "closest_pair", "closest_time_s",
                                             "min_pair_m", "min_true_h_at_closest", "at_closest_12_m",
                                             "at_closest_13_m", "at_closest_23_m", "closest_decision_s",
                                             "min_row_gap_at_closest_decision")}
    return s


def analyze(out):
    cfg = read_json(out / "config.json")
    hashes = read_json(BASE / "prior_hashes.json")
    for name, digest in hashes["input"].items():
        assert hashlib.sha256((BASE / "source_data" / name).read_bytes()).hexdigest() == digest
    seeds, reps, steps = cfg["seeds"], cfg["replicas"], cfg["steps"]
    _, noise = paired_draws(seeds, reps, steps, 3)
    scene = sim.scene("three_clear")
    with np.load(BASE / "source_data" / "gp.npz") as data:
        tables = dict(zip(data["seeds"], data["table"]))
    summary, groups, exits, certs = {}, {}, [], []
    for group in "ABC":
        with np.load(out / f"{group}.npz", allow_pickle=False) as file:
            archive = dict(file)
        assert all(np.isfinite(a).all() for a in archive.values())
        assert archive["action"].shape == (steps, len(seeds), reps, 3, 2)
        if group in "AB":
            for key, digest in hashes[group].items():
                assert hashlib.sha256(archive[key].tobytes()).hexdigest() == digest, (group, key)
        rows = []
        for i, seed in enumerate(seeds):
            for j in range(reps):
                trial = {k: a[:, i, j] for k, a in archive.items()}
                stats, events, checks = audit_trial(group, trial, tables[seed], noise[:, i, j], scene)
                rows.append(dict(group=group, seed=seed, replica=j+1, **stats))
                exits.extend(dict(seed=seed, replica=j+1, **e) for e in events)
                if checks:
                    certs.append(checks)
        groups[group] = rows
        summary[group] = summarize(rows, cfg["wall_seconds"][group])
    c = summary["C"]
    assert c["car_exits"] == len(exits)
    paired = []
    for a, b, c_row in zip(*groups.values()):
        key = (a["seed"], a["replica"])
        assert key == (b["seed"], b["replica"]) == (c_row["seed"], c_row["replica"])
        row = dict(seed=key[0], replica=key[1])
        for metric in ("car_exits", "longest_s", "tail_s", "team_at_end", "min_pair_m",
                       "team_triggers", "car_triggers", "changed_car_actions", "terminal_mean_error_m"):
            for g in (a, b, c_row):
                row[g["group"] + "_" + metric] = g[metric]
            row["C_minus_B_" + metric] = c_row[metric] - b[metric]
        paired.append(row)
    summary["paired_C_vs_B"] = dict(
        fewer_exits=sum(r["C_minus_B_car_exits"] < 0 for r in paired),
        longer_streak=sum(r["C_minus_B_longest_s"] > FINE_DT/2 for r in paired),
        higher_minimum_separation=sum(r["C_minus_B_min_pair_m"] > 1e-8 for r in paired),
        lower_minimum_separation=sum(r["C_minus_B_min_pair_m"] < -1e-8 for r in paired))
    summary["joint_audit"] = dict(
        status_counts=np.sum([r["status_counts"] for r in certs], axis=0).tolist(),
        max_scaled_primal=max(r["max_scaled_primal"] for r in certs),
        max_relative_stationarity=max(r["max_relative_stationarity"] for r in certs),
        exits_before_team_arrival=sum(e["before_first_team_entry"] for e in exits),
        exits_while_estimated_outside=sum(not e["estimated_in_at_decision"] for e in exits),
        max_exit_distance_m=max((e["max_distance_m"] for e in exits), default=None))
    write_csv(out / "per_trial.csv", groups["A"] + groups["B"] + groups["C"])
    write_csv(out / "paired.csv", paired)
    if exits:
        write_csv(out / "C_exits.csv", exits)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(analyze(parser.parse_args().results), indent=2))
