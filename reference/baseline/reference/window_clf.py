"""Fixed-deadline position CLF for the three-car frozen-policy experiment.

The original single-step solver accepts one affine soft CLF row, c*v+d <= slack.
Only those two coefficients change. All actual speeds still pass through the
original local safety bounds, analytic QP and infeasibility fallback.
"""
import numpy as np

import simulation as sim


def target_value(distance, steps):
    """Integrate dV/dt = -0.8*sqrt(V) for one nominal window, with V = r**2."""
    target_radius = np.maximum(0.0, distance - 0.5 * sim.CLF_RATE * steps * sim.DT)
    return np.square(target_radius)


def preview_action(state, goals):
    """Deterministic bounded grid actions for the forecast suffix only.

    Aim the nearer end of the car towards its goal (reverse is allowed). Use
    the projection of the remaining displacement to choose a signed speed.
    The actual yaw/speed proposal always comes from the frozen actor.
    """
    delta = goals - state[..., :2]
    theta = state[..., 2]
    direction = np.stack((np.cos(theta), np.sin(theta)), axis=-1)
    projected_speed = np.sum(delta * direction, axis=-1) / sim.DT
    heading_error = np.arctan2(delta[..., 1], delta[..., 0]) - theta
    heading_error = (heading_error + 0.5 * np.pi) % np.pi - 0.5 * np.pi
    speed = 0.5 * np.rint(2.0 * np.clip(projected_speed, sim.VS[0], sim.VS[-1]))
    yaw = np.rint(np.clip(heading_error / sim.DT, sim.WS[0], sim.WS[-1]))
    return np.stack((speed, yaw), axis=-1)


def forecast_step(state, action, gp):
    """Unicycle midpoint nominal predictor plus GP mean. No plant state/noise."""
    yaw = action[..., 1]
    theta_mid = state[..., 2] + 0.5 * sim.DT * yaw
    stride = sim.DT * np.stack((np.cos(theta_mid), np.sin(theta_mid)), axis=-1)
    predicted = state + sim.DT * gp[..., :3]
    predicted[..., :2] += stride * action[..., :1]
    predicted[..., 2] = sim.wrap(predicted[..., 2] + sim.DT * yaw)
    return predicted, stride


def terminal_row(offset, stride, radius, target):
    """Secant majorant of the terminal squared position error on v in [-1, 1].

    For fixed future controls and headings, the nominal terminal error is
    offset + stride*v. For a planar coordinate uncertainty of +/-radius, the
    worst squared error is sum((abs(offset + stride*v) + radius)**2).
    It is convex in v, so its secant is an upper bound on the input interval.
    Divide by one DT since only the current one-step speed is optimized.
    """
    v_lo, v_hi = sim.VS[0], sim.VS[-1]
    width = radius[..., None]
    upper_lo = np.sum(np.square(np.abs(offset + v_lo * stride) + width), axis=-1)
    upper_hi = np.sum(np.square(np.abs(offset + v_hi * stride) + width), axis=-1)
    slope = (upper_hi - upper_lo) / (v_hi - v_lo)
    return slope / sim.DT, (upper_lo - slope * v_lo - target) / sim.DT


class WindowCLF:
    def __init__(self, recovery_rule='original'):
        if recovery_rule not in ('original', 'catchup'):
            raise ValueError("Unknown recovery rule.")
        self.recovery_rule = recovery_rule
        self.target = None
        self.recovery = None

    def begin(self, estimate, goals, steps):
        distance = np.linalg.norm(estimate[..., :2] - goals, axis=-1)
        next_target = target_value(distance, steps)
        if self.target is None:
            self.target = next_target
            self.recovery = np.zeros(distance.shape, dtype=bool)
        else:
            # A missed deadline cannot be erased by anchoring a new target at a
            # worse state. The recovery rule changes only the one-step CLF row.
            self.recovery = np.square(distance) > self.target + 1e-10
            self.target = np.where(self.recovery, self.target, next_target)

    def rows(self, remaining, estimate, raw, goals, obstacles, tables, gp, terms):
        """Choose original or window CLF rows separately for each vehicle.

        The forecast is a candidate, not a commitment to execute its yaw sequence.
        Recheck at every real step with the same deadline. A hard-unsafe preview
        anywhere in a team sends that team's vehicles to the original CLF row.
        """
        if self.target is None or remaining < 1:
            raise ValueError("Begin a window with a positive remaining length.")
        use_window = ~self.recovery
        catchup = self.recovery & (self.recovery_rule == 'catchup')
        if use_window.any():
            v = raw[..., 0]
            hard_bad = sim.violates_bounds(v, *sim.speed_bounds(terms, v))
            use_window &= ~hard_bad.any(axis=-1, keepdims=True)
        if not (use_window.any() or catchup.any()):
            return terms, use_window

        predicted, stride = forecast_step(estimate, raw, gp)
        # Retain the reproduction's planar margin at every predicted step.
        # A general multistep tube including heading uncertainty is not proved.
        radius = sim.DT * (sim.BETA * gp[..., 3] + sim.EST_RATE_BOUND)
        modified = terms.copy()

        def write_rows(selected):
            offset = predicted[..., :2] - goals - stride * raw[..., :1]
            c, d = terminal_row(offset, stride, radius, self.target)
            modified[..., 2][selected] = c[selected]
            modified[..., 3][selected] = d[selected]

        if catchup.any():
            # The overdue target must be pursued on the current step. No
            # hypothetical future steering or shifted deadline in this branch.
            write_rows(catchup)
        if not use_window.any():
            return modified, use_window
        for _ in range(1, remaining):
            action = preview_action(predicted, goals)
            gp_next = sim.gp_predict(tables, predicted[..., 2])
            next_terms = sim.qp_terms(predicted, goals, obstacles, gp_next)
            v = action[..., 0]
            hard_bad = sim.violates_bounds(v, *sim.speed_bounds(next_terms, v))
            use_window &= ~hard_bad.any(axis=-1, keepdims=True)
            if not use_window.any():
                return modified, use_window
            predicted, _ = forecast_step(predicted, action, gp_next)
            radius += sim.DT * (sim.BETA * gp_next[..., 3] + sim.EST_RATE_BOUND)

        write_rows(use_window)
        return modified, use_window
