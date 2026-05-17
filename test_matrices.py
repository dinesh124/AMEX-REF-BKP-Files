import jax.numpy as jnp
from jax_cad.math import (
    translation_matrix, scale_matrix, mmul, mvmul, mvmul_dir, axis_angle_to_quat, quat_to_matrix
)

def test_matrices():
    # Translation
    t = jnp.array([1.0, 2.0, 3.0])
    tm = translation_matrix(t)

    p = jnp.array([10.0, 10.0, 10.0])
    assert jnp.allclose(mvmul(tm, p), jnp.array([11.0, 12.0, 13.0]))
    # Direction shouldn't be affected by translation
    assert jnp.allclose(mvmul_dir(tm, p), jnp.array([10.0, 10.0, 10.0]))

    # Scale
    s = jnp.array([2.0, 0.5, -1.0])
    sm = scale_matrix(s)

    assert jnp.allclose(mvmul(sm, p), jnp.array([20.0, 5.0, -10.0]))
    assert jnp.allclose(mvmul_dir(sm, p), jnp.array([20.0, 5.0, -10.0]))

    # Matrix Multiplication
    ts_m = mmul(tm, sm)
    # Applying T then S (T * S) to a column vector means S is applied first, then T.
    # v' = T * S * v
    # S(10,10,10) = (20,5,-10)
    # T(20,5,-10) = (21,7,-7)
    assert jnp.allclose(mvmul(ts_m, p), jnp.array([21.0, 7.0, -7.0]))

    # Batched
    p_b = jnp.array([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]])
    res_b = mvmul(tm, p_b)
    assert res_b.shape == (2, 3)
    assert jnp.allclose(res_b[0], jnp.array([2.0, 3.0, 4.0]))
    assert jnp.allclose(res_b[1], jnp.array([3.0, 4.0, 5.0]))

    print("Matrix tests passed!")

if __name__ == "__main__":
    test_matrices()
