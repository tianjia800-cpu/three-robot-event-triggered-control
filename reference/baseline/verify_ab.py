"""Check saved A/B trajectories and produce per-trial and paired results."""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize_scalar

from goal_region import GOAL_RADIUS, ROOT, SENSOR_NOISE, TOL, reference_turn, sim
from check_results import exact_flow
from run_window_clf import paired_draws


SIGNS = np.asarray(list(itertools.product([-1., 1.], repeat=2)))
SUBSTEPS = 10


def n(mask):
    return int(np.count_nonzero(mask))


def time_in_zone(mask, dt):
    both_ends = mask[1:] & mask[:-1]
    transitions = np.diff(np.r_[False, both_ends, False].astype(np.int8))
    start, end = np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1)
    lengths = end - start
    longest = lengths.max(initial=0) * dt
    ending = lengths[-1] * dt if lengths.size and end[-1] == len(both_ends) else 0.
    return float(longest), float(ending), float(both_ends.sum() * dt)


def physical_metrics(state, action, goals):
    """Midpoint simulator at the sample nodes, exact-flow interpolation between nodes."""
    steps = len(action)
    dt = sim.DT / SUBSTEPS
    fine = np.empty((steps * SUBSTEPS + 1, 3, 2))
    fine[::SUBSTEPS] = state[..., :2]
    for j in range(1, SUBSTEPS):
        fine[j::SUBSTEPS] = exact_flow(state[:-1], action, j * dt)[..., :2]
    distance = np.linalg.norm(fine - goals, axis=-1)
    inside = distance <= GOAL_RADIUS
    exits = inside[:-1] & ~inside[1:]
    both_ends = inside[:-1] & inside[1:]
    team = inside.all(axis=-1)
    longest, tail, total = time_in_zone(team, dt)
    left, right = np.triu_indices(3, 1)
    pairs = np.linalg.norm(fine[:, left] - fine[:, right], axis=-1)
    close = (pairs < sim.XI).any(axis=-1)
    coarse = inside[::SUBSTEPS]
    coarse_exits = coarse[:-1] & ~coarse[1:]
    out = dict(
        car_exits=n(exits), car_exits_sample_nodes=n(coarse_exits),
        car_entries=n(~inside[:-1] & inside[1:]),
        car_inside_seconds=float(both_ends.sum() * dt),
        cars_ever_inside=n(inside.any(axis=0)), cars_inside_at_end=n(inside[-1]),
        team_inside_at_end=int(team[-1]), team_inside_ever=int(team.any()),
        team_exits=n(team[:-1] & ~team[1:]), team_longest_s=longest,
        team_end_streak_s=tail, team_total_inside_s=total,
        team_ends_with_1s=int(tail >= 1. - 1e-10),
        final_mean_distance_m=float(distance[-1].mean()), final_max_distance_m=float(distance[-1].max()),
        min_pair_m=float(pairs.min()), below_1m_anywhere=int(close.any()),
        team_below_1m_seconds=float(np.sum(close[:-1] & close[1:]) * dt),
        team_final_and_all_pairs_always_1m=int(team[-1] and not close.any()),
    )
    for k, (i, j) in enumerate(zip(left, right)):
        out[f"min_pair_{i+1}{j+1}_m"] = float(pairs[:, k].min())
    return out, coarse, coarse_exits, distance


def corners_residual(offset, stride, width, speed):
    points = offset[..., None, :] + speed[..., None, None] * stride[..., None, :] + SIGNS * width[..., None, :]
    return (np.max(np.sum(points**2, axis=-1), axis=-1) - GOAL_RADIUS**2) / sim.DT


def keeping_bounds(offset, stride, width):
    """Intersect the four exact quadratic next-position disk inequalities in v."""
    corners = offset[..., None, :] + SIGNS * width[..., None, :]
    a = (stride**2).sum(-1)[..., None]
    b = np.sum(corners * stride[..., None, :], axis=-1)
    center = -b / a
    perpendicular_sq = np.sum(corners**2, axis=-1) - b**2 / a
    spare = GOAL_RADIUS**2 + sim.DT * TOL - perpendicular_sq
    half = np.sqrt(np.maximum(spare, 0.) / a)
    lower = np.maximum(-1., np.max(center - half, axis=-1))
    upper = np.minimum(1., np.min(center + half, axis=-1))
    possible = np.all(spare >= 0, axis=-1) & (lower <= upper)
    return lower, upper, possible


def diagnose_exits(coarse_inside, exits, fine_distance, offset, stride, width, low, high, empty,
                   gate, called, failed, after):
    """For each physical exit, look for a velocity meeting both current local rows."""
    steps, cars = np.nonzero(exits)
    if not steps.size:
        return []
    off, st, wd = offset[steps, cars], stride[steps, cars], width[steps, cars]
    gl, gu, box_ok = keeping_bounds(off, st, wd)
    sl, su = low[steps, cars], high[steps, cars]
    common_lower, common_upper = np.maximum(gl, sl), np.minimum(gu, su)
    common = box_ok & ~empty[steps, cars] & (common_lower <= common_upper)
    # Supply a speed witness whenever the exact interval intersection is nonempty.
    witness = 0.5 * (common_lower + common_upper)
    assert np.all(corners_residual(off, st, wd, witness)[common] <= TOL + 1e-9)
    knots = np.stack([corners_residual(off, st, wd, np.full(len(off), v)) for v in sim.VS], axis=-1)
    entries = [np.flatnonzero(~coarse_inside[:-1, i] & coarse_inside[1:, i]) + 1 for i in range(3)]
    details = []
    for j, (k, i) in enumerate(zip(steps, cars)):
        if not gate[k, i]:
            branch = "estimated_outside"
        elif not called[k, i]:
            branch = "raw_passed"
        elif failed[k, i]:
            branch = "safety_fallback"
        elif after[k, i] > TOL:
            branch = "correction_predicts_outside"
        else:
            branch = "correction_predicts_inside"
        pl_possible = False
        if not empty[k, i]:
            candidates = np.r_[sl[j], su[j], sim.VS[(sim.VS >= sl[j]) & (sim.VS <= su[j])]]
            pl_possible = bool(np.min(np.interp(candidates, sim.VS, knots[j])) <= TOL)
        assert not pl_possible or common[j]
        index = np.searchsorted(entries[i], k+1, side="right")
        returned = index < len(entries[i])
        end = entries[i][index] if returned else len(coarse_inside)-1
        peak = np.max(fine_distance[k*SUBSTEPS:(end*SUBSTEPS+1), i])
        details.append(dict(car=int(i+1), step=int(k), first_outside_node_s=float((k+1)*sim.DT),
                            branch=branch, region_alone_feasible=int(box_ok[j]),
                            region_plus_local_safety_feasible=int(common[j]),
                            area_and_safety_speed_witness=float(witness[j]) if common[j] else "",
                            qp_row_without_slack_feasible=int(pl_possible),
                            max_distance_during_excursion_m=float(peak), returned_to_region=int(returned)))
    return details


def joint_speed_checks(group, exits, terms, offset, stride, width, gate):
    """Counterfactual LP at observed exits. It never feeds an action into the rollout."""
    cache = {}
    for e in exits:
        names = ["team_safety_feasible", "joint_keep_exiting_car", "joint_keep_all_estimated_inside"]
        for name in names:
            e[name] = ""
        if group != "B" or e["branch"] != "correction_predicts_outside":
            continue
        k, car = e["step"], e["car"] - 1
        gl, gu, ok = keeping_bounds(offset[k], stride[k], width[k])
        matrix = terms[k, :, 7:10].copy()
        matrix[np.diag_indices(3)] += terms[k, :, 0]
        floor = terms[k, :, 1]
        requirements = [(), (car,), tuple(np.flatnonzero(gate[k]).tolist())]
        for name, protect in zip(names, requirements):
            key = (k, protect)
            if key not in cache:
                possible = all(ok[i] for i in protect)
                if possible:
                    bounds = [(gl[i], gu[i]) if i in protect else (-1., 1.) for i in range(3)]
                    res = linprog(np.zeros(3), A_ub=-matrix, b_ub=-floor+TOL,
                                  bounds=bounds, method="highs",
                                  options={"primal_feasibility_tolerance": 1e-9})
                    assert res.status in (0, 2), res.message
                    possible = res.success
                    if possible:
                        assert (matrix @ res.x >= floor - TOL - 3e-9).all()
                        if protect:
                            residual = corners_residual(offset[k], stride[k], width[k], res.x)
                            assert (residual[list(protect)] <= TOL + 3e-9).all()
                cache[key] = int(possible)
            e[name] = cache[key]
        assert e[names[2]] <= e[names[1]] <= e[names[0]]


def check_optima(speed, executed, low, high, values):
    """Verify every piecewise-QP optimum by one-sided derivatives, plus SciPy samples."""
    if len(speed) == 0:
        return 0, 0.
    knots = sim.VS
    slopes = np.diff(values, axis=-1) / np.diff(knots)
    # At a knot, a convex objective need only have opposite one-sided derivatives.
    ix = np.arange(len(speed))
    nearest = knots[np.abs(executed[:, None] - knots).argmin(-1)]
    v = np.where(np.abs(executed - nearest) <= 1e-10, nearest, executed)
    left = np.clip(np.searchsorted(knots, v, side="left") - 1, 0, len(knots) - 2)
    right = np.clip(np.searchsorted(knots, v, side="right") - 1, 0, len(knots) - 2)
    f = values[ix, left] + slopes[ix, left] * (v - knots[left])
    penalty_deriv = 2 * sim.SLACK_WEIGHT * np.maximum(0, f)
    base_deriv = 2 * (v - speed)
    assert (base_deriv + penalty_deriv * slopes[ix, left] <= 2e-7)[v > low + 2e-8].all()
    assert (base_deriv + penalty_deriv * slopes[ix, right] >= -2e-7)[v < high - 2e-8].all()
    assert ((executed >= low - 1e-8) & (executed <= high + 1e-8)).all()
    chosen = np.unique(np.linspace(0, len(v) - 1, min(len(v), 12), dtype=int))
    worst = 0.
    for k in chosen:
        def cost(x):
            gap = max(0., np.interp(x, knots, values[k]))
            return (x - speed[k])**2 + sim.SLACK_WEIGHT * gap**2
        candidates = [low[k], high[k]]
        if high[k] - low[k] > 1e-10:
            res = minimize_scalar(cost, bounds=(low[k], high[k]), method="bounded", options={"xatol": 1e-14})
            assert res.success
            candidates.append(res.x)
        ref_value = min(cost(x) for x in candidates)
        excess = max(0., cost(executed[k]) - ref_value)
        assert excess <= 1e-8 * (1 + ref_value)
        worst = max(worst, excess)
    return len(chosen), float(worst)


def analyze_trial(group, z, table, noise, goals, obstacles):
    state, est, raw, action = (z[k] for k in ["state", "est", "raw", "action"])
    called, failed = z["qp"], z["failed"]
    v, exv = raw[..., 0], action[..., 0]
    x = est[:-1]
    gp = sim.gp_predict(table[None], x[None, ..., 2])[0]
    terms = sim.qp_terms(x, goals, obstacles, gp)
    low, high, empty = sim.speed_bounds(terms, v)
    hard = sim.violates_bounds(v, low, high, empty)
    joint_bad = sim.violates_bounds(exv, *sim.speed_bounds(terms, exv))
    c, d = terms[..., 2], terms[..., 3]
    original_clf = c * v + d > TOL
    legacy_action, legacy_calls, legacy_fails = sim.apply_filter(terms, raw, 2)
    np.testing.assert_array_equal(raw[..., 0], sim.ACTIONS[z["actor"], 0])
    np.testing.assert_array_equal(raw[..., 1], reference_turn(sim.observe(x, goals, obstacles)[..., :2]))
    np.testing.assert_array_equal(action[..., 1], raw[..., 1])
    expected_state = sim.integrate(state[:-1], action)
    expected_state[..., 2] = sim.wrap(expected_state[..., 2])
    np.testing.assert_allclose(expected_state, state[1:], rtol=0, atol=1e-11)
    expected_est = sim.observer_update(x, action, state[1:], gp, noise)
    np.testing.assert_allclose(expected_est, est[1:], rtol=0, atol=1e-11)

    in_gate = np.linalg.norm(x[..., :2] - goals, axis=-1) <= GOAL_RADIUS
    mid = x[..., 2] + 0.5 * sim.DT * raw[..., 1]
    gp_mid = sim.gp_predict(table[None], mid[None])[0]
    offset = x[..., :2] - goals + sim.DT * gp_mid[..., :2]
    stride = sim.DT * np.stack((np.cos(mid), np.sin(mid)), axis=-1)
    obs = state[1:-1] + noise[:-1]
    obs_pos = np.full_like(x[..., :2], 0.05)
    obs_yaw = np.zeros_like(x[..., 2])
    obs_pos[1:] = np.abs(x[1:, ..., :2] - obs[..., :2]) + SENSOR_NOISE
    obs_yaw[1:] = np.abs(sim.wrap(x[1:, ..., 2] - obs[..., 2])) + SENSOR_NOISE
    vmax = max(abs(sim.VS[0]), abs(sim.VS[-1]))
    rate = sim.BETA * gp_mid[..., 3] + sim.EST_RATE_BOUND + 2 * vmax * np.sin(np.minimum(np.pi, obs_yaw) / 2)
    width = obs_pos + sim.DT * rate[..., None]
    raw_exact = corners_residual(offset, stride, width, v)
    exe_exact = corners_residual(offset, stride, width, exv)
    region_clf = raw_exact > TOL
    alt_clf = np.where(in_gate, region_clf, original_clf)
    alt_called = hard | alt_clf
    used_clf = alt_clf if group == "B" else original_clf
    np.testing.assert_array_equal(called, hard | used_clf)
    np.testing.assert_array_equal(failed, called & empty)
    np.testing.assert_array_equal(hard & ~called, np.zeros_like(called))
    legacy_mask = ~in_gate if group == "B" else np.ones_like(in_gate)
    np.testing.assert_allclose(legacy_action[legacy_mask], action[legacy_mask], rtol=0, atol=1e-11)
    np.testing.assert_array_equal(legacy_calls[legacy_mask], called[legacy_mask])
    np.testing.assert_array_equal(legacy_fails[legacy_mask], failed[legacy_mask])
    np.testing.assert_array_equal(action[~called], raw[~called])
    assert np.all(exv[failed] == 0.)

    count_scipy, worst = 0, 0.
    corrected = in_gate & called & ~failed
    if group == "B" and corrected.any():
        off, st, wd = offset[corrected], stride[corrected], width[corrected]
        vals = np.stack([corners_residual(off, st, wd, np.full(len(off), knot)) for knot in sim.VS], axis=-1)
        count_scipy, worst = check_optima(v[corrected], exv[corrected], low[corrected], high[corrected], vals)
    phys, true_in, coarse_exits, fine_distance = physical_metrics(state, action, goals)
    box_miss = np.any(np.abs(state[1:, ..., :2] - goals - offset - stride * exv[..., None]) > width + 1e-9, axis=-1)
    gate_free = in_gate & ~called
    real_end_out = ~true_in[1:]
    physical_exit_groups = [~in_gate, gate_free, in_gate & failed,
                            corrected & (exe_exact > TOL), corrected & (exe_exact <= TOL)]
    exit_counts = [n(coarse_exits & mask) for mask in physical_exit_groups]
    assert sum(exit_counts) == n(coarse_exits)
    among = dict(
        checks=called.size, qp_calls=n(called), qp_failures=n(failed),
        stability_only=n(used_clf & ~hard), safety_only=n(hard & ~used_clf), both=n(hard & used_clf),
        raw_hard_hits=n(hard), missed_raw_hard_hits=n(hard & ~called),
        executed_joint_row_bad=n(joint_bad), yaw_overrides=n(raw[..., 1] != sim.ACTIONS[z["actor"], 1]),
        in_gate=n(in_gate), gate_calls=n(in_gate & called), gate_outside_calls=n(~in_gate & called),
        gate_safe_raw_passed=n(gate_free), gate_free_true_next_outside=n(gate_free & real_end_out),
        gate_safe_raw_passed_true_exit=n(gate_free & coarse_exits), gate_box_miss=n(in_gate & box_miss),
        gate_true_next_outside_after_prediction_pass=n(in_gate & (exe_exact <= TOL) & real_end_out),
        gate_start_truth_disagrees=n(in_gate != true_in[:-1]),
        same_state_A_calls=n(legacy_calls), same_state_B_calls=n(alt_called),
        same_state_A_only_calls=n(legacy_calls & ~alt_called), same_state_B_only_calls=n(~legacy_calls & alt_called),
        region_solved_steps_checked=n(corrected) if group == "B" else 0,
        scipy_crosschecks=count_scipy, max_scipy_cost_excess=worst,
        exits_gate_outside=exit_counts[0], exits_gate_free=exit_counts[1], exits_gate_fallback=exit_counts[2],
        exits_gate_corrected_prediction_out=exit_counts[3], exits_gate_corrected_prediction_in=exit_counts[4],
    )
    assert among["stability_only"] + among["safety_only"] + among["both"] == among["qp_calls"]
    exits = diagnose_exits(true_in, coarse_exits, fine_distance, offset, stride, width,
                           low, high, empty, in_gate, called, failed, exe_exact)
    joint_speed_checks(group, exits, terms, offset, stride, width, in_gate)
    post = [e for e in exits if e["branch"] == "correction_predicts_outside"]
    among.update(exit_post_with_zero_slack_speed=sum(e["qp_row_without_slack_feasible"] for e in post),
                 exit_post_exact_possible_but_qp_row_not=sum(e["region_plus_local_safety_feasible"] -
                                                             e["qp_row_without_slack_feasible"] for e in post),
                 exit_post_local_safety_conflict=sum(e["region_alone_feasible"] -
                                                     e["region_plus_local_safety_feasible"] for e in post),
                 exit_post_region_alone_impossible=sum(1-e["region_alone_feasible"] for e in post),
                 diagnostic_post_team_safety_feasible=sum(e["team_safety_feasible"] for e in post) if group == "B" else 0,
                 diagnostic_post_joint_keep_exiting_car=sum(e["joint_keep_exiting_car"] for e in post) if group == "B" else 0,
                 diagnostic_post_joint_keep_all_estimated_inside=sum(e["joint_keep_all_estimated_inside"] for e in post) if group == "B" else 0,
                 excursions_within_1cm_of_boundary=sum(e["max_distance_during_excursion_m"] <= GOAL_RADIUS+0.01 for e in exits),
                 excursions_beyond_5cm_of_boundary=sum(e["max_distance_during_excursion_m"] > GOAL_RADIUS+0.05 for e in exits))
    return {**among, **phys}, exits


def write_table(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def aggregate(rows, times):
    means = {"final_mean_distance_m", "final_max_distance_m", "team_longest_s", "team_end_streak_s",
             "team_total_inside_s", "team_below_1m_seconds"}
    out = {}
    for key in rows[0]:
        if key in {"group", "seed", "replica"}:
            continue
        values = [row[key] for row in rows]
        if key in means:
            out["mean_" + key] = float(np.mean(values))
        elif key.startswith("min_pair"):
            out[key] = min(values)
        elif key == "max_scipy_cost_excess":
            out[key] = max(values)
        else:
            out[key] = sum(values)
    out["median_team_longest_s"] = float(np.median([row["team_longest_s"] for row in rows]))
    out["median_team_end_streak_s"] = float(np.median([row["team_end_streak_s"] for row in rows]))
    out["min_qp_calls_per_run"] = min(row["qp_calls"] for row in rows)
    out["max_qp_calls_per_run"] = max(row["qp_calls"] for row in rows)
    out["trigger_rate"] = out["qp_calls"] / out["checks"]
    out["exits_per_100_inside_car_seconds"] = 100 * out["car_exits"] / out["car_inside_seconds"]
    out["median_batch_seconds"] = float(np.median(times))
    return out


def analyze(out):
    cfg = json.loads((out / "config.json").read_text(encoding="utf-8"))
    seeds, reps, steps = cfg["seeds"], cfg["replicas"], cfg["steps"]
    _, noise = paired_draws(seeds, reps, steps, 3)
    _, goals, obstacles = sim.scene("three_clear")
    with np.load(ROOT / "source_data" / "gp.npz") as data:
        by_seed = dict(zip(data["seeds"], data["table"]))
    rows, exit_rows = [], []
    summaries = {}
    for group in ("A", "B"):
        with np.load(out / f"{group}.npz", allow_pickle=False) as archive:
            arrays = dict(archive)
        for i, seed in enumerate(seeds):
            for j in range(reps):
                trace = {k: val[:, i, j] for k, val in arrays.items()}
                stats, departures = analyze_trial(group, trace, by_seed[seed], noise[:, i, j], goals, obstacles)
                rows.append(dict(group=group, seed=seed, replica=j+1, **stats))
                exit_rows.extend(dict(group=group, seed=seed, replica=j+1, **e) for e in departures)
        group_rows = [r for r in rows if r["group"] == group]
        summaries[group] = aggregate(group_rows, cfg["timing_seconds"][group])
    paired = []
    a, b = (summaries[k] for k in ("A", "B"))
    for row_a, row_b in zip(rows[:len(rows)//2], rows[len(rows)//2:]):
        assert (row_a["seed"], row_a["replica"]) == (row_b["seed"], row_b["replica"])
        line = dict(seed=row_a["seed"], replica=row_a["replica"])
        for key in ("qp_calls", "car_exits", "team_longest_s", "team_end_streak_s", "team_inside_at_end",
                    "min_pair_m", "final_mean_distance_m", "executed_joint_row_bad", "qp_failures"):
            line["A_" + key] = row_a[key]
            line["B_" + key] = row_b[key]
            line["B_minus_A_" + key] = row_b[key] - row_a[key]
        paired.append(line)
    summaries["paired"] = dict(
        trials=len(paired), fewer_qp_trials=n([r["B_minus_A_qp_calls"] < 0 for r in paired]),
        more_terminal_goal_successes=n([r["B_minus_A_team_inside_at_end"] > 0 for r in paired]),
        lost_terminal_goal_successes=n([r["B_minus_A_team_inside_at_end"] < 0 for r in paired]),
        fewer_exits_trials=n([r["B_minus_A_car_exits"] < 0 for r in paired]),
        smaller_min_distance_trials=n([r["B_minus_A_min_pair_m"] < -1e-8 for r in paired]),
        joint_row_worse_trials=n([r["B_minus_A_executed_joint_row_bad"] > 0 for r in paired]),
        qp_calls_saved=a["qp_calls"] - b["qp_calls"],
        qp_rate_drop_percentage_points=100 * (a["trigger_rate"] - b["trigger_rate"]),
        qp_relative_reduction=(a["qp_calls"] - b["qp_calls"]) / a["qp_calls"])
    assert a["checks"] == b["checks"] == 45000
    assert a["qp_calls"] == 42887 and a["team_inside_at_end"] == 9
    assert abs(a["mean_final_mean_distance_m"] - 0.6307006684928502) < 1e-8
    assert abs(a["min_pair_m"] - 0.03435987928149205) < 1e-7
    write_table(out / "per_trial.csv", rows)
    write_table(out / "paired.csv", paired)
    write_table(out / "exits.csv", exit_rows)
    (out / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    return summaries


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    print(json.dumps(analyze(parser.parse_args().results), indent=2))
