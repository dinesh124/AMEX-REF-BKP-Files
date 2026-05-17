import jax
import jax.numpy as jnp

def sdf_sphere(p, radius):
    """
    SDF for a sphere centered at the origin.
    p: (..., 3) array of query points.
    radius: float, radius of the sphere.
    Returns: (...,) array of distances.
    """
    return jnp.linalg.norm(p, axis=-1) - radius

def sdf_box(p, extents):
    """
    SDF for an axis-aligned box centered at the origin.
    p: (..., 3) array of query points.
    extents: (3,) array of half-extents (width/2, height/2, depth/2).
    Returns: (...,) array of distances.
    """
    d = jnp.abs(p) - extents
    # distance to the outside, clamped to 0 inside
    outside_dist = jnp.linalg.norm(jnp.maximum(d, 0.0), axis=-1)
    # distance to the inside, 0 outside
    inside_dist = jnp.minimum(jnp.max(d, axis=-1), 0.0)
    return outside_dist + inside_dist

def sdf_cylinder(p, radius, height):
    """
    SDF for a cylinder aligned along the Z axis, centered at the origin.
    p: (..., 3) array of query points.
    radius: float, radius of the cylinder.
    height: float, total height of the cylinder.
    Returns: (...,) array of distances.
    """
    # 2D distance to the cylindrical shell
    d_xy = jnp.linalg.norm(p[..., :2], axis=-1) - radius
    # 1D distance to the end caps
    d_z = jnp.abs(p[..., 2]) - height / 2.0

    # Distance is max of both if inside, or the norm of positive parts if outside
    d = jnp.stack([d_xy, d_z], axis=-1)
    outside_dist = jnp.linalg.norm(jnp.maximum(d, 0.0), axis=-1)
    inside_dist = jnp.minimum(jnp.max(d, axis=-1), 0.0)
    return outside_dist + inside_dist

def sdf_torus(p, radius_major, radius_minor):
    """
    SDF for a torus lying in the XY plane, centered at the origin.
    p: (..., 3) array of query points.
    radius_major: float, distance from origin to center of the tube.
    radius_minor: float, radius of the tube.
    Returns: (...,) array of distances.
    """
    # distance from the core circle in XY plane
    q_x = jnp.linalg.norm(p[..., :2], axis=-1) - radius_major
    q = jnp.stack([q_x, p[..., 2]], axis=-1)
    return jnp.linalg.norm(q, axis=-1) - radius_minor

def union(d1, d2):
    """
    Boolean union of two SDFs.
    d1, d2: (...,) arrays of distances.
    Returns: (...,) array of distances.
    """
    return jnp.minimum(d1, d2)

def intersection(d1, d2):
    """
    Boolean intersection of two SDFs.
    d1, d2: (...,) arrays of distances.
    Returns: (...,) array of distances.
    """
    return jnp.maximum(d1, d2)

def difference(d1, d2):
    """
    Boolean difference of two SDFs (d1 - d2).
    d1, d2: (...,) arrays of distances.
    Returns: (...,) array of distances.
    """
    return jnp.maximum(d1, -d2)

def extrude(d_2d, z, thickness):
    """
    Extrudes a 2D SDF along the Z axis.
    d_2d: (...,) array of 2D distances evaluated at the (x, y) coordinates.
    z: (...,) array of local z coordinates.
    thickness: float, total thickness of the extrusion along the Z axis.
    Returns: (...,) array of 3D distances.
    """
    # 1D distance to the caps
    d_z = jnp.abs(z) - thickness / 2.0

    # Distance is max of both if inside, or the norm of positive parts if outside
    d = jnp.stack([d_2d, d_z], axis=-1)
    outside_dist = jnp.linalg.norm(jnp.maximum(d, 0.0), axis=-1)
    inside_dist = jnp.minimum(jnp.max(d, axis=-1), 0.0)
    return outside_dist + inside_dist

def evaluate_voxel_grid(sdf_callable, grid_min, grid_max, resolution):
    """
    Evaluates a 3D SDF over a voxel grid to extract a discrete representation.

    sdf_callable: A callable taking a (..., 3) array of coordinates and returning distances.
    grid_min: (3,) array of minimum grid coordinates (x, y, z).
    grid_max: (3,) array of maximum grid coordinates (x, y, z).
    resolution: (3,) array or tuple of integers specifying the number of voxels along each axis.

    Returns: (resolution[0], resolution[1], resolution[2]) array of distances.
    """
    x = jnp.linspace(grid_min[0], grid_max[0], resolution[0])
    y = jnp.linspace(grid_min[1], grid_max[1], resolution[1])
    z = jnp.linspace(grid_min[2], grid_max[2], resolution[2])

    # Generate grid
    X, Y, Z = jnp.meshgrid(x, y, z, indexing='ij')
    points = jnp.stack([X, Y, Z], axis=-1)

    # Evaluate SDF over the grid
    # Using jax.vmap to map over the first two dimensions of the grid
    # points shape is (rx, ry, rz, 3)
    # vmap over rx, then vmap over ry, sdf_callable expects (rz, 3)
    mapped_sdf = jax.vmap(jax.vmap(sdf_callable))
    distances = mapped_sdf(points)

    return distances
