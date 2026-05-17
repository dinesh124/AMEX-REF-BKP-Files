import jax.numpy as jnp
import numpy as np
from jax_cad.math import (
    qmul, qconjugate, qnorm, qnormalize, qinverse,
    axis_angle_to_quat, quat_to_matrix
)

def test_quats():
    # Identity quat
    q_id = jnp.array([1.0, 0.0, 0.0, 0.0])

    # 90 degrees around Z axis
    axis_z = jnp.array([0.0, 0.0, 1.0])
    q_z90 = axis_angle_to_quat(axis_z, jnp.pi / 2.0)

    # Verify values
    w_expected = jnp.cos(jnp.pi / 4.0)
    z_expected = jnp.sin(jnp.pi / 4.0)
    assert jnp.allclose(q_z90, jnp.array([w_expected, 0.0, 0.0, z_expected]))

    # Multiplication
    assert jnp.allclose(qmul(q_id, q_z90), q_z90)

    # Conjugate & Inverse
    assert jnp.allclose(qconjugate(q_z90), jnp.array([w_expected, 0.0, 0.0, -z_expected]))
    assert jnp.allclose(qinverse(q_z90), qconjugate(q_z90)) # Since norm is 1

    # Norm
    assert jnp.allclose(qnorm(q_z90), 1.0)

    # Matrix conversion
    mat = quat_to_matrix(q_z90)

    # Expected matrix for 90 degree Z rotation
    expected_mat = jnp.array([
        [0.0, -1.0, 0.0, 0.0],
        [1.0,  0.0, 0.0, 0.0],
        [0.0,  0.0, 1.0, 0.0],
        [0.0,  0.0, 0.0, 1.0]
    ])

    assert jnp.allclose(mat, expected_mat, atol=1e-6)

    # Batched tests
    axes = jnp.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    angles = jnp.array([jnp.pi, jnp.pi/2.0])
    q_batch = axis_angle_to_quat(axes, angles)
    assert q_batch.shape == (2, 4)
    mat_batch = quat_to_matrix(q_batch)
    assert mat_batch.shape == (2, 4, 4)

    print("Quaternion tests passed!")

if __name__ == "__main__":
    test_quats()
