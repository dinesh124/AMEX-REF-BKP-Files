import pytest
import jax
import jax.numpy as jnp
from solver import State, Constraints, compute_error, solve

def test_distance_constraint():
    # Two points, distance constrained to 5.0
    # Point 0 is fixed at (0, 0)
    # Point 1 is at (3, 0), so it should move to (5, 0) or (-5, 0).
    points = jnp.array([
        [0.0, 0.0],
        [3.0, 0.0]
    ])
    is_fixed = jnp.array([True, False])

    constraints = Constraints(
        distance_active=jnp.array([True]),
        distance_indices=jnp.array([[0, 1]]),
        distance_targets=jnp.array([5.0]),

        coincident_active=jnp.array([]),
        coincident_indices=jnp.array([]).reshape(0, 2),

        parallel_active=jnp.array([]),
        parallel_indices=jnp.array([]).reshape(0, 4),

        perpendicular_active=jnp.array([]),
        perpendicular_indices=jnp.array([]).reshape(0, 4),

        angle_active=jnp.array([]),
        angle_indices=jnp.array([]).reshape(0, 4),
        angle_targets=jnp.array([]),

        point_on_line_active=jnp.array([]),
        point_on_line_indices=jnp.array([]).reshape(0, 3),
    )

    state = State(points=points, is_fixed=is_fixed, constraints=constraints)

    # Check initial error
    err = compute_error(points, constraints)
    assert jnp.allclose(err, jnp.array([-2.0]))

    # Solve
    solved_state = solve(state)

    # Distance should now be 5.0
    dist = jnp.linalg.norm(solved_state.points[0] - solved_state.points[1])
    assert jnp.allclose(dist, 5.0, atol=1e-5)

    # Point 0 should not move
    assert jnp.allclose(solved_state.points[0], jnp.array([0.0, 0.0]))

def test_triangle_fully_constrained():
    # Triangle with side lengths 3, 4, 5
    # P0 at (0,0) fixed
    # P1 at (3,0) fixed (so it lies on X axis)
    # P2 at (0, 3) moving to (0, 4)

    points = jnp.array([
        [0.0, 0.0],
        [3.0, 0.0],
        [1.0, 5.0] # initial guess for P2
    ])

    is_fixed = jnp.array([True, True, False])

    constraints = Constraints(
        distance_active=jnp.array([True, True, True]),
        distance_indices=jnp.array([
            [0, 1], # P0 to P1
            [0, 2], # P0 to P2
            [1, 2]  # P1 to P2
        ]),
        distance_targets=jnp.array([3.0, 4.0, 5.0]),

        coincident_active=jnp.array([]),
        coincident_indices=jnp.array([]).reshape(0, 2),

        parallel_active=jnp.array([]),
        parallel_indices=jnp.array([]).reshape(0, 4),

        perpendicular_active=jnp.array([]),
        perpendicular_indices=jnp.array([]).reshape(0, 4),

        angle_active=jnp.array([]),
        angle_indices=jnp.array([]).reshape(0, 4),
        angle_targets=jnp.array([]),

        point_on_line_active=jnp.array([]),
        point_on_line_indices=jnp.array([]).reshape(0, 3),
    )

    state = State(points=points, is_fixed=is_fixed, constraints=constraints)

    # JIT the solver to test compatibility
    jit_solve = jax.jit(solve)
    solved_state = jit_solve(state)

    # P2 should be at approximately (0, 4)
    assert jnp.allclose(solved_state.points[2, 0], 0.0, atol=1e-4)
    assert jnp.allclose(solved_state.points[2, 1], 4.0, atol=1e-4)

def test_coincident_constraint():
    points = jnp.array([
        [1.0, 2.0],
        [3.0, 4.0]
    ])
    is_fixed = jnp.array([True, False])

    constraints = Constraints(
        distance_active=jnp.array([]),
        distance_indices=jnp.array([]).reshape(0, 2),
        distance_targets=jnp.array([]),

        coincident_active=jnp.array([True]),
        coincident_indices=jnp.array([[0, 1]]),

        parallel_active=jnp.array([]),
        parallel_indices=jnp.array([]).reshape(0, 4),

        perpendicular_active=jnp.array([]),
        perpendicular_indices=jnp.array([]).reshape(0, 4),

        angle_active=jnp.array([]),
        angle_indices=jnp.array([]).reshape(0, 4),
        angle_targets=jnp.array([]),

        point_on_line_active=jnp.array([]),
        point_on_line_indices=jnp.array([]).reshape(0, 3),
    )

    state = State(points=points, is_fixed=is_fixed, constraints=constraints)
    solved_state = solve(state)

    assert jnp.allclose(solved_state.points[0], solved_state.points[1], atol=1e-5)

def test_parallel_constraint():
    # Line 1: P0 to P1 (Y=0, along X axis)
    # Line 2: P2 to P3 (Starts slanted)
    points = jnp.array([
        [0.0, 0.0], [1.0, 0.0],
        [0.0, 1.0], [1.0, 2.0]
    ])
    is_fixed = jnp.array([True, True, True, False])

    constraints = Constraints(
        distance_active=jnp.array([]),
        distance_indices=jnp.array([]).reshape(0, 2),
        distance_targets=jnp.array([]),

        coincident_active=jnp.array([]),
        coincident_indices=jnp.array([]).reshape(0, 2),

        parallel_active=jnp.array([True]),
        parallel_indices=jnp.array([[0, 1, 2, 3]]),

        perpendicular_active=jnp.array([]),
        perpendicular_indices=jnp.array([]).reshape(0, 4),

        angle_active=jnp.array([]),
        angle_indices=jnp.array([]).reshape(0, 4),
        angle_targets=jnp.array([]),

        point_on_line_active=jnp.array([]),
        point_on_line_indices=jnp.array([]).reshape(0, 3),
    )

    state = State(points=points, is_fixed=is_fixed, constraints=constraints)
    solved_state = solve(state)

    # Line 2 should be parallel to Line 1. Line 1 is Y=0. So Line 2 should have same Y for P2 and P3.
    assert jnp.allclose(solved_state.points[2, 1], solved_state.points[3, 1], atol=1e-5)
