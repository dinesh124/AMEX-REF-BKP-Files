import jax
import jax.numpy as jnp
from functools import partial

# --- B-Spline Basis ---

def bspline_basis(t, knots, degree):
    """
    Evaluates the B-Spline basis functions for a parameter t.

    Args:
        t: A scalar parameter value.
        knots: A 1D jax array of knot values. Must be non-decreasing.
        degree: The degree of the B-Spline curve (integer).

    Returns:
        An array of shape (len(knots) - degree - 1,) representing the evaluated
        basis functions N_{i,p}(t) for all i.
    """
    # Initialize N_{i,0}(t)
    # Special case: allow evaluation at the very last knot.
    # To do this safely without dynamic branching, we check if t is the last knot.
    is_last_knot = jnp.isclose(t, knots[-1]) & jnp.isclose(knots[1:], knots[-1]) & ~jnp.isclose(knots[:-1], knots[-1])
    t_ge = t >= knots[:-1]
    t_lt = t < knots[1:]

    # N is initialized to 1 if t is in the span [knots[i], knots[i+1]), else 0.
    N = jnp.where(t_ge & t_lt | is_last_knot, 1.0, 0.0)

    # Unroll the loop for Cox-de Boor recursion. Since degree is static during JIT,
    # we can use a python for-loop to generate the computation graph.
    # Alternatively, lax.scan can be used if degree were dynamic up to a bound,
    # but unrolling is fine for small degrees (e.g. 1, 2, 3, 4).
    for d in range(1, degree + 1):
        left_num = t - knots[:-d - 1]
        left_den = knots[d:-1] - knots[:-d - 1]
        safe_left_den = jnp.where(left_den == 0, 1.0, left_den)
        left = jnp.where(left_den == 0, 0.0, left_num / safe_left_den) * N[:-1]

        right_num = knots[d + 1:] - t
        right_den = knots[d + 1:] - knots[1:-d]
        safe_right_den = jnp.where(right_den == 0, 1.0, right_den)
        right = jnp.where(right_den == 0, 0.0, right_num / safe_right_den) * N[1:]

        N = left + right

    return N

# --- Curves ---

def eval_bspline_curve(t, control_points, knots, degree):
    """
    Evaluates a point on a B-Spline curve.

    Args:
        t: A scalar parameter value.
        control_points: Array of shape (N, D), where N is number of control points, D is dimension.
        knots: Array of shape (N + degree + 1,) containing the knot vector.
        degree: The degree of the B-Spline curve.

    Returns:
        A D-dimensional vector representing the point on the curve.
    """
    N = bspline_basis(t, knots, degree)
    # We expect len(N) == len(control_points)
    # N has shape (N,) and control_points has shape (N, D)
    return jnp.dot(N, control_points)

def eval_nurbs_curve(t, control_points, weights, knots, degree):
    """
    Evaluates a point on a NURBS curve.

    Args:
        t: A scalar parameter value.
        control_points: Array of shape (N, D)
        weights: Array of shape (N,)
        knots: Array of shape (N + degree + 1,)
        degree: The degree of the curve.

    Returns:
        A D-dimensional vector representing the point on the NURBS curve.
    """
    N = bspline_basis(t, knots, degree)
    weighted_basis = N * weights
    w_sum = jnp.sum(weighted_basis)
    # Avoid division by zero by adding a small epsilon or using where.
    # Assuming valid weights, w_sum > 0.
    w_sum = jnp.where(w_sum == 0, 1e-9, w_sum)
    return jnp.dot(weighted_basis, control_points) / w_sum


# --- Surfaces ---

def eval_bspline_surface(u, v, control_points, knots_u, knots_v, degree_u, degree_v):
    """
    Evaluates a point on a B-Spline surface.

    Args:
        u: Scalar parameter u.
        v: Scalar parameter v.
        control_points: Array of shape (N_u, N_v, D)
        knots_u: Knot vector in u direction of shape (N_u + degree_u + 1,)
        knots_v: Knot vector in v direction of shape (N_v + degree_v + 1,)
        degree_u: Degree in u direction.
        degree_v: Degree in v direction.

    Returns:
        A D-dimensional vector representing the point on the surface.
    """
    N_u = bspline_basis(u, knots_u, degree_u) # shape (N_u,)
    N_v = bspline_basis(v, knots_v, degree_v) # shape (N_v,)

    # Evaluate in u direction first
    # control_points is (N_u, N_v, D). N_u dotted with control_points -> (N_v, D)
    pts_v = jnp.tensordot(N_u, control_points, axes=(0, 0))

    # Then evaluate in v direction
    # N_v is (N_v,), pts_v is (N_v, D). Dot -> (D,)
    return jnp.dot(N_v, pts_v)

def eval_nurbs_surface(u, v, control_points, weights, knots_u, knots_v, degree_u, degree_v):
    """
    Evaluates a point on a NURBS surface.

    Args:
        u, v: Scalar parameters.
        control_points: Array of shape (N_u, N_v, D)
        weights: Array of shape (N_u, N_v)
        knots_u: Array of shape (N_u + degree_u + 1,)
        knots_v: Array of shape (N_v + degree_v + 1,)
        degree_u, degree_v: Degrees.

    Returns:
        A D-dimensional vector representing the point on the NURBS surface.
    """
    N_u = bspline_basis(u, knots_u, degree_u) # (N_u,)
    N_v = bspline_basis(v, knots_v, degree_v) # (N_v,)

    # Compute the bivariate basis function N_{i,j}(u, v) = N_i(u) * N_j(v)
    # Shape: (N_u, N_v)
    N_uv = jnp.outer(N_u, N_v)

    weighted_basis = N_uv * weights # (N_u, N_v)
    w_sum = jnp.sum(weighted_basis)
    w_sum = jnp.where(w_sum == 0, 1e-9, w_sum)

    # Compute the weighted sum of control points
    # (N_u, N_v) tensordot (N_u, N_v, D) -> (D,)
    weighted_pts = jnp.tensordot(weighted_basis, control_points, axes=([0, 1], [0, 1]))

    return weighted_pts / w_sum


# --- Batched Variants ---

# vmap across the first axis of t
eval_bspline_curve_batched = jax.vmap(eval_bspline_curve, in_axes=(0, None, None, None))
eval_nurbs_curve_batched = jax.vmap(eval_nurbs_curve, in_axes=(0, None, None, None, None))

# vmap across the first axis of u and v
eval_bspline_surface_batched = jax.vmap(eval_bspline_surface, in_axes=(0, 0, None, None, None, None, None))
eval_nurbs_surface_batched = jax.vmap(eval_nurbs_surface, in_axes=(0, 0, None, None, None, None, None, None))
