import jax.numpy as jnp
from jax_cad.math import vadd, vsub, vscale, vdot, vcross, vmag, vnormalize

def test_vectors():
    a = jnp.array([1.0, 0.0, 0.0])
    b = jnp.array([0.0, 1.0, 0.0])

    assert jnp.allclose(vadd(a, b), jnp.array([1.0, 1.0, 0.0]))
    assert jnp.allclose(vsub(a, b), jnp.array([1.0, -1.0, 0.0]))
    assert jnp.allclose(vscale(a, 2.0), jnp.array([2.0, 0.0, 0.0]))
    assert jnp.allclose(vdot(a, b), 0.0)
    assert jnp.allclose(vcross(a, b), jnp.array([0.0, 0.0, 1.0]))
    assert jnp.allclose(vmag(a), 1.0)
    assert jnp.allclose(vnormalize(jnp.array([2.0, 0.0, 0.0])), jnp.array([1.0, 0.0, 0.0]))

    # Batched tests
    a_b = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    b_b = jnp.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    assert vdot(a_b, b_b).shape == (2,)
    assert vcross(a_b, b_b).shape == (2, 3)

    print("Vector tests passed!")

if __name__ == "__main__":
    test_vectors()
