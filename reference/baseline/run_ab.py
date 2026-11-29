"""Re-run the frozen three-car goal-region A/B comparison on CPU."""
import argparse
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
import torch

from goal_region import (GOAL_RADIUS, ROOT, SENSOR_NOISE, current_pose_margin,
                         filter_with_goal_region, prediction_box, reference_turn, sim)
from learner import Learner
from run_window_clf import paired_draws


SEEDS = [17, 18, 19, 20, 21]
REPLICAS = 3
STEPS = 1000


def load_inputs():
    data = ROOT / "source_data"
    cfg = json.loads((data / "config.json").read_text(encoding="utf-8-sig"))
    assert cfg["stage"] == "three_clear" and cfg["epochs"] == 200 and cfg["dt"] == sim.DT
    idx = [k for k, mode in enumerate(cfg["modes"]) if mode == "event"]
    assert [cfg["seeds"][k] for k in idx] == SEEDS
    torch.set_num_threads(1)
    actor = Learner(SEEDS, [2] * len(SEEDS), torch.device("cpu"))
    actor.load_indices(data / "networks.pt", idx, actor_only=True)
    actor.actor.eval().requires_grad_(False)
    with np.load(data / "gp.npz") as gp:
        bank = dict(zip(gp["seeds"], gp["table"]))
        tables = np.stack([bank[s] for s in SEEDS])
    return actor, tables, sim.scene(cfg["stage"]), idx


def rollout(group, actor, tables, scene, uniforms, noise, joint_filter=None):
    start, goals, obstacles = scene
    steps, seeds, replicas, cars, _ = uniforms.shape
    shape = (steps, seeds, replicas, cars)
    states = np.empty((steps + 1, seeds, replicas, cars, 3))
    estimates = np.empty_like(states)
    traces = dict(state=states, est=estimates, actor=np.empty(shape, np.uint8),
                  raw=np.empty((*shape, 2)), action=np.empty((*shape, 2)),
                  qp=np.empty(shape, bool), failed=np.empty(shape, bool))
    if group == "C":
        if joint_filter is None:
            raise ValueError("The joint-speed group needs a filter")
        traces["team_status"] = np.empty(shape[:-1], np.uint8)
    state = np.broadcast_to(start, (*shape[1:], 3)).copy()
    estimate = state + sim.initial_error(cars)
    # The known initialization has at most 0.05 m of error per planar component
    # and zero yaw error. Every initial position is outside the goal region.
    pos_margin = np.full_like(estimate[..., :2], 0.05)
    yaw_margin = np.zeros_like(estimate[..., 2])
    local = sim.observe(estimate, goals, obstacles)
    history = np.concatenate((local, local, np.zeros((*local.shape[:-1], 2), np.float32)), axis=-1)
    actor.distribution(history)
    states[0], estimates[0] = state, estimate
    for k in range(steps):
        p = actor.distribution(history)
        ids = np.minimum((uniforms[k] > np.cumsum(p, axis=-1)).sum(axis=-1), len(sim.ACTIONS) - 1)
        proposal = sim.ACTIONS[ids]
        proposal[..., 1] = reference_turn(history[..., :2])
        gp = sim.gp_predict(tables, estimate[..., 2])
        terms = sim.qp_terms(estimate, goals, obstacles, gp)
        if group == "A":
            action, called, failed = sim.apply_filter(terms, proposal, 2)
        else:
            inside = np.linalg.norm(estimate[..., :2] - goals, axis=-1) <= GOAL_RADIUS
            box = None
            if np.any(inside):
                mid = estimate[..., 2] + 0.5 * sim.DT * proposal[..., 1]
                gp_mid = sim.gp_predict(tables, mid)
                goals_all = np.broadcast_to(goals, estimate[..., :2].shape)
                box = prediction_box(estimate[inside], goals_all[inside], proposal[..., 1][inside],
                                     gp_mid[inside], pos_margin[inside], yaw_margin[inside])
            if group == "C":
                action, called, failed, status = joint_filter(terms, proposal, inside, box)
                traces["team_status"][k] = status
            else:
                action, called, failed = filter_with_goal_region(terms, proposal, inside, box)
        state = sim.integrate(state, action)
        state[..., 2] = sim.wrap(state[..., 2])
        estimate = sim.observer_update(estimate, action, state, gp, noise[k])
        if group in ("B", "C"):
            # This measurement is delivered after executing k, for the decision at k+1.
            pos_margin, yaw_margin = current_pose_margin(estimate, state + noise[k])
        next_local = sim.observe(estimate, goals, obstacles)
        history = np.concatenate((next_local, local, action.astype(np.float32)), axis=-1)
        local = next_local
        states[k+1], estimates[k+1] = state, estimate
        traces["actor"][k], traces["raw"][k], traces["action"][k] = ids, proposal, action
        traces["qp"][k], traces["failed"][k] = called, failed
    return traces


def run(out, repeats):
    if repeats < 1:
        raise ValueError("timing-repeats must be positive")
    if out.exists():
        raise FileExistsError(f"Choose a new output directory: {out}")
    actor, tables, scene, indices = load_inputs()
    uniforms, noise = paired_draws(SEEDS, REPLICAS, STEPS, len(scene[0]))
    traces, timings = {}, {"A": [], "B": []}
    with torch.inference_mode():
        for n in range(repeats):
            for group in (("A", "B") if n % 2 == 0 else ("B", "A")):
                start = perf_counter()
                trace = rollout(group, actor, tables, scene, uniforms, noise)
                timings[group].append(perf_counter() - start)
                if group not in traces:
                    traces[group] = trace
                else:
                    for key, val in trace.items():
                        np.testing.assert_array_equal(val, traces[group][key])
    a = traces["A"]
    assert a["qp"].sum() == 42887 and a["failed"].sum() == 3251
    np.testing.assert_array_equal(a["qp"].sum(axis=(0, 2, 3)), [8795, 8529, 8579, 8280, 8704])
    assert np.count_nonzero(a["raw"][..., 1] != sim.ACTIONS[a["actor"], 1]) == 40603
    input_names = ["config.json", "gp.npz", "networks.pt"]
    config = dict(seeds=SEEDS, replicas=REPLICAS, steps=STEPS, dt_s=sim.DT, episode=200,
                  goal_radius_m=GOAL_RADIUS, sensor_component_bound=SENSOR_NOISE,
                  weight_indices=indices, rng_prefix=20261127, device="CPU", torch_threads=1,
                  numpy=np.__version__, scipy=scipy.__version__, torch=str(torch.__version__),
                  python=platform.python_version(), timing_seconds=timings,
                  one_step_gp_multiplier=sim.BETA, rate_margin=sim.EST_RATE_BOUND,
                  slack_weight=sim.SLACK_WEIGHT, speed_knots=sim.VS.tolist(),
                  inputs_sha256={n: hashlib.sha256((ROOT / "source_data" / n).read_bytes()).hexdigest()
                                 for n in input_names})
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    for group, trace in traces.items():
        np.savez_compressed(out / f"{group}.npz", **trace)
    from verify_ab import analyze
    return analyze(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    summary = run(args.out, args.timing_repeats)
    print(json.dumps(summary, indent=2))
