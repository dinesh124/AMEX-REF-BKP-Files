import jax
import jax.numpy as jnp

def bspline_basis(t, knots, degree):
    is_last_knot = jnp.isclose(t, knots[-1]) & jnp.isclose(knots[1:], knots[-1]) & ~jnp.isclose(knots[:-1], knots[-1])
    t_ge = t >= knots[:-1]
    t_lt = t < knots[1:]
    N = jnp.where(t_ge & t_lt | is_last_knot, 1.0, 0.0)

    for d in range(1, degree + 1):
        left_num = t - knots[:-d - 1]
        left_den = knots[d:-1] - knots[:-d - 1]
        left = jnp.where(left_den == 0, 0.0, left_num / left_den) * N[:-1]

        right_num = knots[d + 1:] - t
        right_den = knots[d + 1:] - knots[1:-d]
        right = jnp.where(right_den == 0, 0.0, right_num / right_den) * N[1:]

        N = left + right

    return N

def eval_curve(t, control_points, knots, degree):
    N = bspline_basis(t, knots, degree)
    return jnp.dot(N, control_points)

# Test
knots = jnp.array([0., 0., 0., 1., 2., 3., 4., 4., 4.])
control_points = jnp.array([
    [0., 0.],
    [1., 1.],
    [2., -1.],
    [3., 1.],
    [4., -1.],
    [5., 0.]
])
degree = 2

eval_curve_vmap = jax.vmap(eval_curve, in_axes=(0, None, None, None))
t_vals = jnp.linspace(0., 4., 10)
points = eval_curve_vmap(t_vals, control_points, knots, degree)
print("Points:\n", points)
