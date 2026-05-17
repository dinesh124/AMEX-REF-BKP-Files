import jax
import jax.numpy as jnp
from flax import struct

@struct.dataclass
class SketchState:
    # Entity counters
    num_points: jnp.int32
    num_lines: jnp.int32
    num_circles: jnp.int32
    num_arcs: jnp.int32
    num_workplanes: jnp.int32

    # Points
    points_coords: jax.Array  # Shape: (MAX_POINTS, 3), dtype: float32 (x, y, z)

    # Lines
    lines_start_point_id: jax.Array  # Shape: (MAX_LINES,), dtype: int32
    lines_end_point_id: jax.Array    # Shape: (MAX_LINES,), dtype: int32

    # Circles
    circles_center_point_id: jax.Array  # Shape: (MAX_CIRCLES,), dtype: int32
    circles_workplane_id: jax.Array     # Shape: (MAX_CIRCLES,), dtype: int32
    circles_radius: jax.Array           # Shape: (MAX_CIRCLES,), dtype: float32

    # Arcs
    arcs_center_point_id: jax.Array  # Shape: (MAX_ARCS,), dtype: int32
    arcs_start_point_id: jax.Array   # Shape: (MAX_ARCS,), dtype: int32
    arcs_end_point_id: jax.Array     # Shape: (MAX_ARCS,), dtype: int32

    # Workplanes
    workplanes_origin_point_id: jax.Array  # Shape: (MAX_WORKPLANES,), dtype: int32
    workplanes_u_axis: jax.Array           # Shape: (MAX_WORKPLANES, 3), dtype: float32
    workplanes_v_axis: jax.Array           # Shape: (MAX_WORKPLANES, 3), dtype: float32


@struct.dataclass
class ConstraintState:
    # Constraint counter
    num_constraints: jnp.int32

    # Constraint parameters
    constraint_types: jax.Array  # Shape: (MAX_CONSTRAINTS,), dtype: int32
    entity_id_a: jax.Array       # Shape: (MAX_CONSTRAINTS,), dtype: int32
    entity_id_b: jax.Array       # Shape: (MAX_CONSTRAINTS,), dtype: int32
    values: jax.Array            # Shape: (MAX_CONSTRAINTS,), dtype: float32


def init_sketch_state(
    max_points: int,
    max_lines: int,
    max_circles: int,
    max_arcs: int,
    max_workplanes: int
) -> SketchState:
    """Initializes an empty SketchState with zero-filled arrays of the specified maximum sizes."""
    return SketchState(
        num_points=jnp.int32(0),
        num_lines=jnp.int32(0),
        num_circles=jnp.int32(0),
        num_arcs=jnp.int32(0),
        num_workplanes=jnp.int32(0),
        points_coords=jnp.zeros((max_points, 3), dtype=jnp.float32),
        lines_start_point_id=jnp.zeros(max_lines, dtype=jnp.int32),
        lines_end_point_id=jnp.zeros(max_lines, dtype=jnp.int32),
        circles_center_point_id=jnp.zeros(max_circles, dtype=jnp.int32),
        circles_workplane_id=jnp.zeros(max_circles, dtype=jnp.int32),
        circles_radius=jnp.zeros(max_circles, dtype=jnp.float32),
        arcs_center_point_id=jnp.zeros(max_arcs, dtype=jnp.int32),
        arcs_start_point_id=jnp.zeros(max_arcs, dtype=jnp.int32),
        arcs_end_point_id=jnp.zeros(max_arcs, dtype=jnp.int32),
        workplanes_origin_point_id=jnp.zeros(max_workplanes, dtype=jnp.int32),
        workplanes_u_axis=jnp.zeros((max_workplanes, 3), dtype=jnp.float32),
        workplanes_v_axis=jnp.zeros((max_workplanes, 3), dtype=jnp.float32),
    )


def init_constraint_state(max_constraints: int) -> ConstraintState:
    """Initializes an empty ConstraintState with zero-filled arrays of the specified maximum size."""
    return ConstraintState(
        num_constraints=jnp.int32(0),
        constraint_types=jnp.zeros(max_constraints, dtype=jnp.int32),
        entity_id_a=jnp.zeros(max_constraints, dtype=jnp.int32),
        entity_id_b=jnp.zeros(max_constraints, dtype=jnp.int32),
        values=jnp.zeros(max_constraints, dtype=jnp.float32),
    )


def add_point(state: SketchState, x: float, y: float, z: float) -> SketchState:
    """Adds a 3D point to the sketch state and returns the new state."""
    idx = state.num_points
    coords = jnp.array([x, y, z], dtype=jnp.float32)
    new_coords = jax.lax.dynamic_update_slice(state.points_coords, coords[None, :], (idx, 0))
    return state.replace(
        points_coords=new_coords,
        num_points=idx + 1
    )


def add_line(state: SketchState, start_point_id: int, end_point_id: int) -> SketchState:
    """Adds a line connecting two points to the sketch state and returns the new state."""
    idx = state.num_lines
    start_id = jnp.array([start_point_id], dtype=jnp.int32)
    end_id = jnp.array([end_point_id], dtype=jnp.int32)

    new_start_points = jax.lax.dynamic_update_slice(state.lines_start_point_id, start_id, (idx,))
    new_end_points = jax.lax.dynamic_update_slice(state.lines_end_point_id, end_id, (idx,))

    return state.replace(
        lines_start_point_id=new_start_points,
        lines_end_point_id=new_end_points,
        num_lines=idx + 1
    )


def add_circle(state: SketchState, center_point_id: int, workplane_id: int, radius: float) -> SketchState:
    """Adds a circle to the sketch state and returns the new state."""
    idx = state.num_circles
    c_id = jnp.array([center_point_id], dtype=jnp.int32)
    wp_id = jnp.array([workplane_id], dtype=jnp.int32)
    r = jnp.array([radius], dtype=jnp.float32)

    new_centers = jax.lax.dynamic_update_slice(state.circles_center_point_id, c_id, (idx,))
    new_workplanes = jax.lax.dynamic_update_slice(state.circles_workplane_id, wp_id, (idx,))
    new_radii = jax.lax.dynamic_update_slice(state.circles_radius, r, (idx,))

    return state.replace(
        circles_center_point_id=new_centers,
        circles_workplane_id=new_workplanes,
        circles_radius=new_radii,
        num_circles=idx + 1
    )


def add_arc(state: SketchState, center_point_id: int, start_point_id: int, end_point_id: int) -> SketchState:
    """Adds an arc to the sketch state and returns the new state."""
    idx = state.num_arcs
    c_id = jnp.array([center_point_id], dtype=jnp.int32)
    s_id = jnp.array([start_point_id], dtype=jnp.int32)
    e_id = jnp.array([end_point_id], dtype=jnp.int32)

    new_centers = jax.lax.dynamic_update_slice(state.arcs_center_point_id, c_id, (idx,))
    new_starts = jax.lax.dynamic_update_slice(state.arcs_start_point_id, s_id, (idx,))
    new_ends = jax.lax.dynamic_update_slice(state.arcs_end_point_id, e_id, (idx,))

    return state.replace(
        arcs_center_point_id=new_centers,
        arcs_start_point_id=new_starts,
        arcs_end_point_id=new_ends,
        num_arcs=idx + 1
    )


def add_workplane(state: SketchState, origin_point_id: int, u_axis: jax.Array, v_axis: jax.Array) -> SketchState:
    """Adds a workplane to the sketch state and returns the new state."""
    idx = state.num_workplanes
    o_id = jnp.array([origin_point_id], dtype=jnp.int32)
    u_vec = jnp.array(u_axis, dtype=jnp.float32)
    v_vec = jnp.array(v_axis, dtype=jnp.float32)

    new_origins = jax.lax.dynamic_update_slice(state.workplanes_origin_point_id, o_id, (idx,))
    new_u_axes = jax.lax.dynamic_update_slice(state.workplanes_u_axis, u_vec[None, :], (idx, 0))
    new_v_axes = jax.lax.dynamic_update_slice(state.workplanes_v_axis, v_vec[None, :], (idx, 0))

    return state.replace(
        workplanes_origin_point_id=new_origins,
        workplanes_u_axis=new_u_axes,
        workplanes_v_axis=new_v_axes,
        num_workplanes=idx + 1
    )


def add_constraint(state: ConstraintState, constraint_type: int, entity_id_a: int, entity_id_b: int, value: float) -> ConstraintState:
    """Adds a constraint to the constraint state and returns the new state."""
    idx = state.num_constraints
    c_type = jnp.array([constraint_type], dtype=jnp.int32)
    e_a = jnp.array([entity_id_a], dtype=jnp.int32)
    e_b = jnp.array([entity_id_b], dtype=jnp.int32)
    val = jnp.array([value], dtype=jnp.float32)

    new_types = jax.lax.dynamic_update_slice(state.constraint_types, c_type, (idx,))
    new_a = jax.lax.dynamic_update_slice(state.entity_id_a, e_a, (idx,))
    new_b = jax.lax.dynamic_update_slice(state.entity_id_b, e_b, (idx,))
    new_values = jax.lax.dynamic_update_slice(state.values, val, (idx,))

    return state.replace(
        constraint_types=new_types,
        entity_id_a=new_a,
        entity_id_b=new_b,
        values=new_values,
        num_constraints=idx + 1
    )


def get_point_coordinates(state: SketchState, point_ids: jax.Array) -> jax.Array:
    """
    Extracts the 3D coordinates for the given point IDs.

    Args:
        state: The current SketchState.
        point_ids: An array of point IDs to extract.

    Returns:
        An array of shape (..., 3) containing the coordinates.
    """
    return state.points_coords[point_ids]
