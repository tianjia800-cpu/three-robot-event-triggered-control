"""The only alternative stability row in the paired goal-region experiment."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
import simulation as sim


GOAL_RADIUS = 0.20
SENSOR_NOISE = 0.002  # Both x/y (m) and heading (rad), as in the paired simulator.
TOL = 1e-8


def reference_turn(local_goal):
    """Bounded grid turn toward the nearer forward or reverse goal bearing."""
    bearing = np.arctan2(local_goal[..., 1], local_goal[..., 0])
    error = np.where(np.cos(bearing) >= 0, bearing, sim.wrap(bearing - np.pi))
    target = np.clip(4 * error, sim.WS[0], sim.WS[-1])
    return sim.WS[np.argmin(np.abs(target[..., None] - sim.WS), axis=-1)]


def current_pose_margin(estimate, measurement):
    # The measurement is already available when the current decision is made.
    pos = np.abs(estimate[..., :2] - measurement[..., :2]) + SENSOR_NOISE
    yaw = np.abs(sim.wrap(estimate[..., 2] - measurement[..., 2])) + SENSOR_NOISE
    return pos, yaw


def prediction_box(estimate, goals, yaw, gp_mid, pos_margin, yaw_margin):
    """Next position minus goal is modeled as offset + stride * v + a box error."""
    dt = sim.DT
    mid = estimate[..., 2] + 0.5 * dt * yaw
    stride = dt * np.stack((np.cos(mid), np.sin(mid)), axis=-1)
    offset = estimate[..., :2] - goals + dt * gp_mid[..., :2]
    vmax = max(abs(sim.VS[0]), abs(sim.VS[-1]))
    yaw_speed_margin = 2 * vmax * np.sin(0.5 * np.minimum(yaw_margin, np.pi))
    drift_margin = sim.BETA * gp_mid[..., 3] + sim.EST_RATE_BOUND
    width = pos_margin + dt * (drift_margin + yaw_speed_margin)[..., None]
    return offset, stride, width


def box_residual(offset, stride, width, speed):
    farthest = np.abs(offset + stride * speed[..., None]) + width
    return (np.sum(farthest**2, axis=-1) - GOAL_RADIUS**2) / sim.DT


def knot_residuals(offset, stride, width):
    farthest = np.abs(offset[..., None, :] + sim.VS[:, None] * stride[..., None, :]) + width[..., None, :]
    return (np.sum(farthest**2, axis=-1) - GOAL_RADIUS**2) / sim.DT


def soft_region_speeds(speed, low, high, values):
    """Solve the convex, piecewise-affine soft row on the hard safe interval.

    The candidate grid speeds are interpolation knots, so every raw-action
    decision is exact for the stated error box. Each segment is one affine
    QP row for continuous corrections, with the same slack cost as the baseline.
    """
    knot = sim.VS
    slopes = np.diff(values, axis=-1) / np.diff(knot)
    intercepts = values[..., :-1] - slopes * knot[:-1]
    # Original hard-row tolerances allow a sub-nanounit inversion. In that
    # case NumPy's clip in the baseline returns high, a singleton to this QP.
    lower = np.maximum(np.minimum(low, high)[..., None], knot[:-1])
    upper = np.minimum(high[..., None], knot[1:])
    v0 = speed[..., None]
    weight = sim.SLACK_WEIGHT
    opt = np.where(slopes * v0 + intercepts > 0,
                   (v0 - weight * slopes * intercepts) / (1 + weight * slopes**2), v0)
    opt = np.clip(opt, lower, upper)
    slack = np.maximum(0, slopes * opt + intercepts)
    costs = np.where(lower <= upper, (opt - v0)**2 + weight * slack**2, np.inf)
    if not np.isfinite(costs.min(axis=-1)).all():
        raise ValueError("Region solver received an empty speed interval")
    best = np.argmin(costs, axis=-1)
    return np.take_along_axis(opt, best[..., None], axis=-1)[..., 0]


def filter_with_goal_region(terms, proposal, inside, box):
    speed = proposal[..., 0]
    c, d = terms[..., 2], terms[..., 3]
    residual = c * speed + d
    if np.any(inside):
        offset, stride, width = box
        residual[inside] = box_residual(offset, stride, width, speed[inside])
    low, high, empty = sim.speed_bounds(terms, speed)
    called = sim.violates_bounds(speed, low, high, empty) | (residual > TOL)
    failed = called & empty
    solved = called & ~empty
    result = proposal.copy()
    outside_solve = solved & ~inside
    vr, cr, dr = speed[outside_solve], c[outside_solve], d[outside_solve]
    opt = np.where(cr * vr + dr > 0,
                   (vr - sim.SLACK_WEIGHT * cr * dr) / (1 + sim.SLACK_WEIGHT * cr**2), vr)
    result[..., 0][outside_solve] = np.clip(opt, low[outside_solve], high[outside_solve])
    if np.any(solved & inside):
        selected = solved[inside]
        values = knot_residuals(offset[selected], stride[selected], width[selected])
        mask = solved & inside
        result[..., 0][mask] = soft_region_speeds(speed[mask], low[mask], high[mask], values)
    # The no-solution fallback is identical to simulation.apply_filter.
    result[..., 0][failed] = 0
    return result, called, failed
