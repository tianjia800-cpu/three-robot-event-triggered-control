"""A sampled event gate that rechecks previously executed team speeds."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "reference"))
from joint_filter import filter_joint, joint_rows
from goal_region import TOL, knot_residuals, sim

HELD = 5
CACHED = 6
HARD_TOL = 1e-10
CACHE_SIZE = 16


def admissible(terms, speed, inside, box):
    """Zero-slack certificate for the current yaw, speed limits and three joint rows."""
    matrix, floor = joint_rows(terms)
    gap = (matrix @ speed[..., None])[..., 0] - floor
    hard = (gap >= -HARD_TOL) & (speed >= -1.) & (speed <= 1.)
    residual = terms[..., 2] * speed + terms[..., 3]
    if inside.any():
        v = speed[inside]
        knots = sim.VS
        values = knot_residuals(*box)
        lo = np.clip(np.searchsorted(knots, v, side="right") - 1, 0, len(knots)-2)
        row = np.arange(len(v))
        fraction = (v - knots[lo]) / (knots[lo+1] - knots[lo])
        residual[inside] = values[row, lo] + fraction * (values[row, lo+1] - values[row, lo])
    return hard, residual <= TOL


def subset_box(box, inside, teams):
    if box is None or not inside[teams].any():
        return None
    selected = np.broadcast_to(teams[..., None], inside.shape)[inside]
    return tuple(part[selected] for part in box)


def terminal_reuse(terms, box, history, present, tables):
    """Select certified speeds from the past commands with low predicted motion."""
    # Every car in these teams is estimated inside; undo the compact car axis.
    values = knot_residuals(*box).reshape(len(terms), 3, len(sim.VS))
    v = history                         # team, historical command, car
    knots = sim.VS
    lo = np.clip(np.searchsorted(knots, v, side="right")-1, 0, len(knots)-2)
    grid = np.broadcast_to(values[:, None], (*v.shape, len(knots)))
    left = np.take_along_axis(grid, lo[..., None], axis=-1)[..., 0]
    right = np.take_along_axis(grid, (lo+1)[..., None], axis=-1)[..., 0]
    res = left + (right-left) * ((v-knots[lo]) / (knots[lo+1]-knots[lo]))
    ok_car = present[..., None] & (res <= TOL) & (np.abs(v) <= 1.)
    matrix, floor = joint_rows(terms)
    gap = np.einsum("tij,tkj->tki", matrix, v) - floor[:, None]
    accepted = ok_car.all(-1) & (gap >= -HARD_TOL).all(-1)
    direction = box[1].reshape(len(terms), 3, 2) / sim.DT
    angle = np.arctan2(direction[..., 1], direction[..., 0])
    drift = sim.gp_predict(tables, angle)[..., :2]
    target = -(direction * drift).sum(-1)
    # For fixed direction, subtracting the perpendicular drift energy does not
    # affect the ranking by the predicted planar speed squared.
    cost = (v-target[:, None, :])**2
    scores = np.where(accepted, cost.sum(-1), np.inf)
    team = np.arange(len(terms))
    best = np.argmin(scores, axis=1)
    selected = history[team, best].copy()
    found = accepted[team, best]
    # A historical speed from each car may be combined into one new team vector.
    # Validate the coupled rows after composing it. This switch is an event.
    best_car = np.argmin(np.where(ok_car, cost, np.inf), axis=1)
    mixed = np.take_along_axis(v, best_car[:, None, :], axis=1)[:, 0, :]
    mixed_ok = ok_car.any(axis=1).all(-1) & ((matrix @ mixed[..., None])[..., 0] >= floor-HARD_TOL).all(-1)
    mixed_score = ((mixed-target)**2).sum(-1)
    prefer = mixed_ok & (~found | (mixed_score < scores[team, best]))
    selected[prefer] = mixed[prefer]
    found = found | mixed_ok
    return selected, found


class HoldGate:
    """Keep the most recent executed speeds while their current certificate passes."""

    def __init__(self, tables):
        self.tables = tables
        self.previous = None
        self.history = self.present = self.next_slot = None

    def __call__(self, terms, proposal, inside, box):
        if self.previous is None:
            action, flags, failed, status = filter_joint(terms, proposal, inside, box)
        else:
            hard, soft = admissible(terms, self.previous, inside, box)
            refresh = ~(hard & soft).all(axis=-1)
            refresh |= ~inside.all(axis=-1)
            action = proposal.copy()
            action[..., 0] = self.previous
            flags = np.zeros_like(inside)
            failed = np.zeros_like(inside)
            status = np.full(refresh.shape, HELD, np.uint8)
            lookup = refresh & inside.all(axis=-1)
            if lookup.any():
                tables = self.tables[np.nonzero(lookup)[0]]
                saved, found = terminal_reuse(terms[lookup], subset_box(box, inside, lookup),
                                              self.history[lookup], self.present[lookup], tables)
                used = lookup.copy()
                used[lookup] = found
                action[..., 0][used] = saved[found]
                status[used] = CACHED
                refresh &= ~used
            if refresh.any():
                box_part = subset_box(box, inside, refresh)
                updates = filter_joint(terms[refresh], proposal[refresh], inside[refresh], box_part)
                action[refresh], flags[refresh], failed[refresh], status[refresh] = updates
        speed = action[..., 0]
        if self.previous is None:
            self.history = np.zeros((*speed.shape[:-1], CACHE_SIZE, speed.shape[-1]))
            self.present = np.zeros(self.history.shape[:-1], bool)
            self.next_slot = np.zeros(speed.shape[:-1], np.intp)
            changed = np.ones(speed.shape[:-1], bool)
        else:
            changed = (speed != self.previous).any(axis=-1)
        idx = np.nonzero(changed)
        slot = self.next_slot[idx]
        self.history[(*idx, slot)] = speed[idx]
        self.present[(*idx, slot)] = True
        self.next_slot[idx] = (slot + 1) % CACHE_SIZE
        self.previous = speed.copy()
        return action, flags, failed, status
