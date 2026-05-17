import jax.numpy as jnp
from jax_cad.math import (
    distance_point_to_point, distance_point_to_line,
    distance_point_to_plane, project_point_onto_plane,
    vnormalize
)

def test_geometry():
    p1 = jnp.array([1.0, 2.0, 3.0])
    p2 = jnp.array([4.0, 6.0, 3.0]) # dist = sqrt(3^2 + 4^2 + 0^2) = 5

    assert jnp.allclose(distance_point_to_point(p1, p2), 5.0)

    # Point to line
    p = jnp.array([1.0, 1.0, 0.0])
    l_org = jnp.array([0.0, 0.0, 0.0])
    l_dir = jnp.array([1.0, 0.0, 0.0]) # X axis
    # The point (1, 1, 0) is distance 1 from the X axis
    assert jnp.allclose(distance_point_to_line(p, l_org, l_dir), 1.0)

    # Point to plane
    p = jnp.array([5.0, 5.0, 5.0])
    pl_org = jnp.array([0.0, 0.0, 0.0])
    pl_norm = vnormalize(jnp.array([0.0, 1.0, 0.0])) # XZ plane
    # Point is at y=5, distance to XZ plane is 5
    assert jnp.allclose(distance_point_to_plane(p, pl_org, pl_norm), 5.0)

    # Project point onto plane
    proj = project_point_onto_plane(p, pl_org, pl_norm)
    # The projection should set y to 0
    assert jnp.allclose(proj, jnp.array([5.0, 0.0, 5.0]))

    # Batched distances
    p_b = jnp.array([[1.0, 1.0, 0.0], [2.0, 3.0, 0.0]])
    dist_b = distance_point_to_line(p_b, l_org, l_dir)
    assert dist_b.shape == (2,)
    assert jnp.allclose(dist_b[0], 1.0)
    assert jnp.allclose(dist_b[1], 3.0)

    print("Geometry tests passed!")

if __name__ == "__main__":
    test_geometry()
