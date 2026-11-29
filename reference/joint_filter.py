"""Joint projection for the three-car, obstacle-free reproduction scene."""
from pathlib import Path
import sys

import numpy as np
import osqp
from scipy import sparse
from scipy.optimize import linprog, lsq_linear, minimize, nnls

BASE = Path(__file__).resolve().parent / "baseline"
sys.path.insert(0, str(BASE))
from goal_region import (TOL, box_residual, knot_residuals, sim, soft_region_speeds)


RAW, SEPARABLE, COUPLED, RECOVERED, EMPTY = range(5)
SQRT_WEIGHT = np.sqrt(sim.SLACK_WEIGHT)
EYE = np.eye(3)


def joint_rows(terms):
    matrix = terms[..., 7:10].copy()
    cars = np.arange(3)
    matrix[..., cars, cars] += terms[..., 0]
    return matrix, terms[..., 1]


def constraints(matrix, floor, inside, slope, intercept):
    """G z >= h with z=(three speeds, three scaled nonnegative slacks)."""
    eye6 = np.eye(6)
    blocks = [eye6[:3], -eye6[:3], eye6[3:], np.column_stack((matrix, np.zeros((3, 3))))]
    rhs = [-np.ones(6), np.zeros(3), floor]
    for i in range(3):
        n = 4 if inside[i] else 1
        faces = np.zeros((n, 6))
        faces[:, i] = -slope[i, :n]
        faces[:, i+3] = 1.0 / SQRT_WEIGHT
        blocks.append(faces)
        rhs.append(intercept[i, :n])
    g, h = np.vstack(blocks), np.concatenate(rhs)
    scale = np.maximum(1e-12, np.linalg.norm(g, axis=1))
    return g / scale[:, None], h / scale


def kkt_residual(g, h, z, target):
    """Relative stationarity and primal error for projection onto half spaces."""
    distances = g @ z - h
    active = distances <= 2e-7
    grad = z - target
    scale = 1.0 + np.linalg.norm(grad)
    if active.any():
        normals = g[active].T
        try:
            _, error = nnls(normals, grad, maxiter=max(100, 10 * normals.shape[1]))
        except (RuntimeError, np.linalg.LinAlgError):
            fit = lsq_linear(normals, grad, bounds=(0., np.inf), method="bvls", tol=1e-13)
            error = np.linalg.norm(normals @ fit.x - grad)
    else:
        error = np.linalg.norm(grad)
    return max(0., -float(distances.min())), float(error / scale)


def coupled_speed(matrix, floor, inside, slope, intercept, raw):
    g, h = constraints(matrix, floor, inside, slope, intercept)
    target = np.r_[raw, np.zeros(3)]
    solver = osqp.OSQP()
    solver.setup(P=sparse.eye(6, format="csc"), q=-target, A=sparse.csc_matrix(g),
                 l=h, u=np.full(len(h), np.inf), verbose=False, polishing=True,
                 eps_abs=1e-9, eps_rel=1e-9, max_iter=6000, check_termination=10)
    answer = solver.solve(raise_error=False)
    if answer.info.status_val in (1, 2):
        primal, stationary = kkt_residual(g, h, answer.x, target)
        if primal <= 3e-9 and stationary <= 3e-7:
            return np.clip(answer.x[:3], -1., 1.), COUPLED

    # A failure to converge is not evidence of infeasibility. Test the hard
    # subsystem with a different solver first. Soft rows are always extensible.
    feas = linprog(np.zeros(3), A_ub=-matrix, b_ub=-floor,
                   bounds=[(-1., 1.)]*3, method="highs",
                   options={"primal_feasibility_tolerance":1e-9})
    if feas.status == 2:
        return np.zeros(3), EMPTY
    if not feas.success:
        raise ArithmeticError(feas.message)
    slack = np.maximum(0., (slope * feas.x[:, None] + intercept).max(axis=1))
    initial = np.r_[feas.x, SQRT_WEIGHT * slack]
    opt = minimize(lambda x: 0.5 * np.sum((x-target)**2), initial,
                   jac=lambda x: x-target,
                   constraints=[dict(type="ineq", fun=lambda x: g @ x-h, jac=lambda x: g)],
                   method="SLSQP", options=dict(ftol=2e-12, maxiter=220))
    primal, stationary = kkt_residual(g, h, opt.x, target)
    if primal > 1e-8 or stationary > 8e-7:
        raise ArithmeticError(f"Uncertified joint solution: {primal:g}, {stationary:g}, {opt.message}")
    return np.clip(opt.x[:3], -1., 1.), RECOVERED


def filter_joint(terms, proposal, inside, box):
    """Use B's unmodified per-car triggers. A team solves once if any fires."""
    raw = proposal[..., 0]
    if raw.shape[-1] != 3 or np.any(terms[..., 4] != -1.) or np.any(terms[..., 5] != 1.) or np.any(terms[..., 6]):
        raise ValueError("This comparison requires the three-car scene without static obstacles")
    matrix, floor = joint_rows(terms)
    c, d = terms[..., 2], terms[..., 3]
    res = c*raw + d
    # With only the speed box, the objective splits into three scalar optima.
    # If they also meet the joint hard rows, they solve the original joint QP.
    unc = np.where(res > 0, (raw-sim.SLACK_WEIGHT*c*d)/(1+sim.SLACK_WEIGHT*c*c), raw)
    unc = np.clip(unc, -1., 1.)
    slope = np.repeat(c[..., None], 4, axis=-1)
    intercept = np.repeat(d[..., None], 4, axis=-1)
    if inside.any():
        values = knot_residuals(*box)
        region_slopes = np.diff(values, axis=-1) / np.diff(sim.VS)
        slope[inside] = region_slopes
        intercept[inside] = values[..., :-1] - region_slopes * sim.VS[:-1]
        res[inside] = box_residual(*box, raw[inside])
        ones = np.ones_like(raw[inside])
        unc[inside] = soft_region_speeds(raw[inside], -ones, ones, values)
    flags = sim.violates_bounds(raw, *sim.speed_bounds(terms, raw)) | (res > TOL)
    request = flags.any(axis=-1)
    status = np.where(request, SEPARABLE, RAW).astype(np.uint8)
    speed = np.where(request[..., None], unc, raw)
    hard_gap = (matrix @ unc[..., None])[..., 0] - floor
    for idx in zip(*np.nonzero(request & (hard_gap < -1e-10).any(axis=-1))):
        speed[idx], status[idx] = coupled_speed(matrix[idx], floor[idx], inside[idx],
                                               slope[idx], intercept[idx], raw[idx])
    action = proposal.copy()
    action[..., 0] = speed
    failed = np.broadcast_to((status == EMPTY)[..., None], raw.shape)
    return action, flags, failed, status
