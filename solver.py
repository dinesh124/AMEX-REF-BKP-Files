import jax
import jax.numpy as jnp
from flax import struct
from typing import Tuple

@struct.dataclass
class Constraints:
    # active masks for each constraint type
    distance_active: jax.Array
    coincident_active: jax.Array
    parallel_active: jax.Array
    perpendicular_active: jax.Array
    angle_active: jax.Array
    point_on_line_active: jax.Array

    # Distance constraint: [p1_idx, p2_idx] and target_distance
    distance_indices: jax.Array # shape (N_dist, 2)
    distance_targets: jax.Array # shape (N_dist,)

    # Coincident constraint: [p1_idx, p2_idx]
    coincident_indices: jax.Array # shape (N_coinc, 2)

    # Parallel constraint: [l1_p1, l1_p2, l2_p1, l2_p2]
    parallel_indices: jax.Array # shape (N_parallel, 4)

    # Perpendicular constraint: [l1_p1, l1_p2, l2_p1, l2_p2]
    perpendicular_indices: jax.Array # shape (N_perp, 4)

    # Angle constraint: [l1_p1, l1_p2, l2_p1, l2_p2] and target_angle (in radians)
    angle_indices: jax.Array # shape (N_angle, 4)
    angle_targets: jax.Array # shape (N_angle,)

    # Point on line constraint: [point_idx, line_p1, line_p2]
    point_on_line_indices: jax.Array # shape (N_pol, 3)

@struct.dataclass
class State:
    points: jax.Array # shape (N_points, 2)
    is_fixed: jax.Array # shape (N_points,), boolean mask where True means point is fixed
    constraints: Constraints

def _dist_error(points, indices, target, active):
    p1 = points[indices[0]]
    p2 = points[indices[1]]
    dist = jnp.linalg.norm(p1 - p2)
    # Return residual. If inactive, error is 0.
    return jnp.where(active, dist - target, 0.0)

def _coinc_error(points, indices, active):
    p1 = points[indices[0]]
    p2 = points[indices[1]]
    # Since coincident restricts 2 DoF (x and y), we return 2 residuals
    return jnp.where(active, p1 - p2, jnp.zeros(2))

def _parallel_error(points, indices, active):
    l1_p1 = points[indices[0]]
    l1_p2 = points[indices[1]]
    l2_p1 = points[indices[2]]
    l2_p2 = points[indices[3]]

    v1 = l1_p2 - l1_p1
    v2 = l2_p2 - l2_p1

    # Cross product in 2D should be zero for parallel lines
    # v1.x * v2.y - v1.y * v2.x
    cross = v1[0] * v2[1] - v1[1] * v2[0]
    return jnp.where(active, cross, 0.0)

def _perpendicular_error(points, indices, active):
    l1_p1 = points[indices[0]]
    l1_p2 = points[indices[1]]
    l2_p1 = points[indices[2]]
    l2_p2 = points[indices[3]]

    v1 = l1_p2 - l1_p1
    v2 = l2_p2 - l2_p1

    # Dot product should be zero for perpendicular lines
    dot = jnp.dot(v1, v2)
    return jnp.where(active, dot, 0.0)

def _angle_error(points, indices, target, active):
    l1_p1 = points[indices[0]]
    l1_p2 = points[indices[1]]
    l2_p1 = points[indices[2]]
    l2_p2 = points[indices[3]]

    v1 = l1_p2 - l1_p1
    v2 = l2_p2 - l2_p1

    # Angle between two vectors
    dot = jnp.dot(v1, v2)
    det = v1[0] * v2[1] - v1[1] * v2[0]
    angle = jnp.arctan2(det, dot)

    # Minimal angle difference
    diff = angle - target
    # Wrap to [-pi, pi]
    diff = (diff + jnp.pi) % (2 * jnp.pi) - jnp.pi
    return jnp.where(active, diff, 0.0)

def _point_on_line_error(points, indices, active):
    p = points[indices[0]]
    l_p1 = points[indices[1]]
    l_p2 = points[indices[2]]

    v_line = l_p2 - l_p1
    v_point = p - l_p1

    # Cross product should be 0 if point is collinear with the line
    cross = v_line[0] * v_point[1] - v_line[1] * v_point[0]
    return jnp.where(active, cross, 0.0)

def compute_error(points: jax.Array, constraints: Constraints) -> jax.Array:
    """
    Computes a 1D array of residuals for all constraints.
    """
    residuals = []

    # Distance
    if constraints.distance_active.size > 0:
        dist_res = jax.vmap(_dist_error, in_axes=(None, 0, 0, 0))(
            points, constraints.distance_indices, constraints.distance_targets, constraints.distance_active
        )
        residuals.append(dist_res.flatten())

    # Coincident
    if constraints.coincident_active.size > 0:
        coinc_res = jax.vmap(_coinc_error, in_axes=(None, 0, 0))(
            points, constraints.coincident_indices, constraints.coincident_active
        )
        residuals.append(coinc_res.flatten())

    # Parallel
    if constraints.parallel_active.size > 0:
        par_res = jax.vmap(_parallel_error, in_axes=(None, 0, 0))(
            points, constraints.parallel_indices, constraints.parallel_active
        )
        residuals.append(par_res.flatten())

    # Perpendicular
    if constraints.perpendicular_active.size > 0:
        perp_res = jax.vmap(_perpendicular_error, in_axes=(None, 0, 0))(
            points, constraints.perpendicular_indices, constraints.perpendicular_active
        )
        residuals.append(perp_res.flatten())

    # Angle
    if constraints.angle_active.size > 0:
        angle_res = jax.vmap(_angle_error, in_axes=(None, 0, 0, 0))(
            points, constraints.angle_indices, constraints.angle_targets, constraints.angle_active
        )
        residuals.append(angle_res.flatten())

    # Point on line
    if constraints.point_on_line_active.size > 0:
        pol_res = jax.vmap(_point_on_line_error, in_axes=(None, 0, 0))(
            points, constraints.point_on_line_indices, constraints.point_on_line_active
        )
        residuals.append(pol_res.flatten())

    if len(residuals) == 0:
        return jnp.array([])

    return jnp.concatenate(residuals)

@struct.dataclass
class SolverState:
    points: jax.Array
    iteration: int
    error_norm: float
    converged: bool
    lambda_factor: float

def solve(state: State, tol: float = 1e-6, max_iters: int = 100, initial_lambda: float = 1e-3) -> State:
    """
    Levenberg-Marquardt solver to satisfy constraints.
    """
    constraints = state.constraints
    is_fixed = state.is_fixed

    # The parameters are the flat array of points
    initial_points = state.points
    flat_shape = initial_points.size

    # We only update non-fixed points.
    # Create a mask for degrees of freedom (True if DoF is free)
    dof_mask = jnp.logical_not(is_fixed)
    # Expand to (N, 2) to match point coordinates
    dof_mask_2d = jnp.stack([dof_mask, dof_mask], axis=-1)
    dof_mask_flat = dof_mask_2d.flatten()

    # Number of constraints
    def objective_fn(pts):
        return compute_error(pts, constraints)

    # Compute the Jacobian of the objective_fn with respect to the points
    jac_fn = jax.jacfwd(objective_fn)

    def cond_fn(val: SolverState):
        return jnp.logical_and(
            val.iteration < max_iters,
            jnp.logical_not(val.converged)
        )

    def body_fn(val: SolverState):
        pts = val.points

        # Evaluate residuals and Jacobian
        residuals = objective_fn(pts)
        J = jac_fn(pts) # shape: (N_residuals, N_points, 2)
        J_flat = J.reshape(residuals.shape[0], -1) # shape: (N_residuals, N_points * 2)

        # Zero out the columns in the Jacobian corresponding to fixed degrees of freedom
        J_flat = J_flat * dof_mask_flat[None, :]

        # Levenberg-Marquardt step
        # J^T J + lambda * diag(J^T J)
        JtJ = jnp.dot(J_flat.T, J_flat)
        diag_JtJ = jnp.diag(jnp.diag(JtJ))

        # Sometimes diag(JtJ) is 0, so we add Identity as fallback
        damping = val.lambda_factor * (diag_JtJ + jnp.eye(JtJ.shape[0]))
        A = JtJ + damping
        b = -jnp.dot(J_flat.T, residuals)

        # Solve for delta
        # If A is singular, we might use lstsq, but LM adds damping so solve should work mostly.
        # But to be safe against underconstrained systems even with damping, we use lstsq or pinv.
        # Actually LM's entire purpose is to make A invertible.
        # But we'll use jax.scipy.linalg.solve if we are sure, or just lstsq.
        delta_flat = jax.scipy.linalg.solve(A, b, assume_a='pos')

        # Update points
        delta = delta_flat.reshape(pts.shape)
        new_pts = pts + delta

        new_residuals = objective_fn(new_pts)
        new_error_norm = jnp.linalg.norm(new_residuals)
        old_error_norm = jnp.linalg.norm(residuals)

        # LM lambda update
        # If error decreased, accept step and decrease lambda
        # If error increased, reject step and increase lambda

        def accept_step(_):
            return new_pts, val.lambda_factor / 10.0, new_error_norm

        def reject_step(_):
            return pts, val.lambda_factor * 10.0, old_error_norm

        pts_next, lambda_next, error_next = jax.lax.cond(
            new_error_norm < old_error_norm,
            accept_step,
            reject_step,
            None
        )

        converged = error_next < tol

        return SolverState(
            points=pts_next,
            iteration=val.iteration + 1,
            error_norm=error_next,
            converged=converged,
            lambda_factor=lambda_next
        )

    # Initial evaluation
    initial_residuals = objective_fn(initial_points)
    initial_error = jnp.linalg.norm(initial_residuals)

    initial_val = SolverState(
        points=initial_points,
        iteration=0,
        error_norm=initial_error,
        converged=initial_error < tol,
        lambda_factor=initial_lambda
    )

    final_val = jax.lax.while_loop(cond_fn, body_fn, initial_val)

    return state.replace(points=final_val.points)
