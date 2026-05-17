import jax.numpy as jnp
from boolean import sdf_sphere, sdf_box, sdf_cylinder, sdf_torus, union, intersection, difference, extrude, evaluate_voxel_grid

def test_primitives():
    p = jnp.array([[0., 0., 0.], [1., 0., 0.], [0., 2., 0.]])
    assert jnp.allclose(sdf_sphere(p, 1.0), jnp.array([-1., 0., 1.]))
    assert jnp.allclose(sdf_box(p, jnp.array([1., 1., 1.])), jnp.array([-1., 0., 1.]))
    assert jnp.allclose(sdf_cylinder(p, 1.0, 2.0), jnp.array([-1., 0., 1.]))
    assert jnp.allclose(sdf_torus(p, 2.0, 0.5), jnp.array([1.5, 0.5, -0.5]))

def test_boolean():
    p = jnp.array([[0.5, 0., 0.], [1.5, 0., 0.]])
    d_sphere = sdf_sphere(p, 1.0)
    d_box = sdf_box(p - jnp.array([1., 0., 0.]), jnp.array([1., 1., 1.]))
    assert jnp.allclose(union(d_sphere, d_box), jnp.array([-0.5, -0.5]))
    assert jnp.allclose(intersection(d_sphere, d_box), jnp.array([-0.5, 0.5]))
    assert jnp.allclose(difference(d_sphere, d_box), jnp.array([0.5, 0.5]))

def test_extrude():
    p = jnp.array([[0., 0., 0.], [1., 0., 0.], [0., 0., 2.]])
    d_2d = jnp.linalg.norm(p[..., :2], axis=-1) - 1.0
    z = p[..., 2]
    assert jnp.allclose(extrude(d_2d, z, 2.0), jnp.array([-1., 0., 1.]))

def test_voxel_grid():
    def my_sphere(p):
        return sdf_sphere(p, 1.0)

    grid_min = jnp.array([-2.0, -2.0, -2.0])
    grid_max = jnp.array([2.0, 2.0, 2.0])
    resolution = (5, 5, 5)
    dist = evaluate_voxel_grid(my_sphere, grid_min, grid_max, resolution)
    assert dist.shape == (5, 5, 5)
    assert jnp.allclose(dist[2, 2, 2], -1.0)

if __name__ == '__main__':
    test_primitives()
    test_boolean()
    test_extrude()
    test_voxel_grid()
    print("All tests passed!")
