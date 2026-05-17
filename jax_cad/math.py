import jax
import jax.numpy as jnp

# =============================================================================
# Vector3 Operations
# =============================================================================

@jax.jit
def vadd(a, b):
    """Adds two vectors. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)
        b: Array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    return jnp.add(a, b)

@jax.jit
def vsub(a, b):
    """Subtracts vector b from vector a. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)
        b: Array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    return jnp.subtract(a, b)

@jax.jit
def vscale(a, scalar):
    """Scales a vector by a scalar. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)
        scalar: Array of shape (...) or scalar float.

    Returns:
        Array of shape (..., 3)
    """
    # Expand scalar dimensions to match vector for broadcasting if it's an array
    scalar = jnp.asarray(scalar)
    if scalar.ndim > 0:
        scalar = jnp.expand_dims(scalar, axis=-1)
    return jnp.multiply(a, scalar)

@jax.jit
def vdot(a, b):
    """Computes the dot product of two vectors. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)
        b: Array of shape (..., 3)

    Returns:
        Array of shape (...)
    """
    return jnp.sum(jnp.multiply(a, b), axis=-1)

@jax.jit
def vcross(a, b):
    """Computes the cross product of two 3D vectors. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)
        b: Array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    return jnp.cross(a, b, axis=-1)

@jax.jit
def vmag(a):
    """Computes the magnitude (length) of vectors. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)

    Returns:
        Array of shape (...)
    """
    return jnp.linalg.norm(a, axis=-1)

@jax.jit
def vnormalize(a):
    """Normalizes vectors to unit length. Supports batched inputs.

    Args:
        a: Array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    norm = jnp.linalg.norm(a, axis=-1, keepdims=True)
    # Avoid division by zero
    norm = jnp.where(norm == 0.0, 1.0, norm)
    return jnp.divide(a, norm)

# =============================================================================
# Quaternion Operations (w, x, y, z)
# =============================================================================

@jax.jit
def qmul(q1, q2):
    """Multiplies two quaternions. Supports batched inputs.

    Args:
        q1: Array of shape (..., 4)
        q2: Array of shape (..., 4)

    Returns:
        Array of shape (..., 4)
    """
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]

    w = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2
    x = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2
    y = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2
    z = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2

    return jnp.stack([w, x, y, z], axis=-1)

@jax.jit
def qconjugate(q):
    """Computes the conjugate of a quaternion. Supports batched inputs.

    Args:
        q: Array of shape (..., 4)

    Returns:
        Array of shape (..., 4)
    """
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return jnp.stack([w, -x, -y, -z], axis=-1)

@jax.jit
def qnorm(q):
    """Computes the magnitude of a quaternion. Supports batched inputs.

    Args:
        q: Array of shape (..., 4)

    Returns:
        Array of shape (...)
    """
    return jnp.linalg.norm(q, axis=-1)

@jax.jit
def qnormalize(q):
    """Normalizes a quaternion to unit length. Supports batched inputs.

    Args:
        q: Array of shape (..., 4)

    Returns:
        Array of shape (..., 4)
    """
    norm = jnp.linalg.norm(q, axis=-1, keepdims=True)
    norm = jnp.where(norm == 0.0, 1.0, norm)
    return jnp.divide(q, norm)

@jax.jit
def qinverse(q):
    """Computes the inverse of a quaternion. Supports batched inputs.

    Args:
        q: Array of shape (..., 4)

    Returns:
        Array of shape (..., 4)
    """
    norm2 = jnp.sum(jnp.square(q), axis=-1, keepdims=True)
    norm2 = jnp.where(norm2 == 0.0, 1.0, norm2)
    return jnp.divide(qconjugate(q), norm2)

@jax.jit
def axis_angle_to_quat(axis, angle):
    """Converts an axis-angle representation to a quaternion.

    Args:
        axis: Normalized array of shape (..., 3)
        angle: Array of shape (...) or scalar float, in radians.

    Returns:
        Array of shape (..., 4)
    """
    angle = jnp.asarray(angle)
    if angle.ndim > 0:
        angle = jnp.expand_dims(angle, axis=-1)

    half_angle = angle / 2.0
    s = jnp.sin(half_angle)
    w = jnp.cos(half_angle)
    # If angle is a scalar, we shouldn't have expanded it above... wait we did
    xyz = axis * s

    if w.ndim < xyz.ndim:
        w = jnp.broadcast_to(w, xyz.shape[:-1] + (1,))

    return jnp.concatenate([w, xyz], axis=-1)

@jax.jit
def quat_to_matrix(q):
    """Converts a quaternion to a 4x4 rotation matrix.

    Args:
        q: Array of shape (..., 4)

    Returns:
        Array of shape (..., 4, 4)
    """
    q = qnormalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]

    x2 = x * x
    y2 = y * y
    z2 = z * z
    xy = x * y
    xz = x * z
    yz = y * z
    wx = w * x
    wy = w * y
    wz = w * z

    m00 = 1.0 - 2.0 * (y2 + z2)
    m01 = 2.0 * (xy - wz)
    m02 = 2.0 * (xz + wy)

    m10 = 2.0 * (xy + wz)
    m11 = 1.0 - 2.0 * (x2 + z2)
    m12 = 2.0 * (yz - wx)

    m20 = 2.0 * (xz - wy)
    m21 = 2.0 * (yz + wx)
    m22 = 1.0 - 2.0 * (x2 + y2)

    # We construct the matrix correctly taking into account batched dimensions
    zero = jnp.zeros_like(w)
    one = jnp.ones_like(w)

    row0 = jnp.stack([m00, m01, m02, zero], axis=-1)
    row1 = jnp.stack([m10, m11, m12, zero], axis=-1)
    row2 = jnp.stack([m20, m21, m22, zero], axis=-1)
    row3 = jnp.stack([zero, zero, zero, one], axis=-1)

    return jnp.stack([row0, row1, row2, row3], axis=-2)

# =============================================================================
# 4x4 Transformation Matrices
# =============================================================================

@jax.jit
def translation_matrix(v):
    """Creates a 4x4 translation matrix from a 3D vector.

    Args:
        v: Array of shape (..., 3)

    Returns:
        Array of shape (..., 4, 4)
    """
    x, y, z = v[..., 0], v[..., 1], v[..., 2]
    zero = jnp.zeros_like(x)
    one = jnp.ones_like(x)

    row0 = jnp.stack([one, zero, zero, x], axis=-1)
    row1 = jnp.stack([zero, one, zero, y], axis=-1)
    row2 = jnp.stack([zero, zero, one, z], axis=-1)
    row3 = jnp.stack([zero, zero, zero, one], axis=-1)

    return jnp.stack([row0, row1, row2, row3], axis=-2)

@jax.jit
def scale_matrix(s):
    """Creates a 4x4 scaling matrix from a 3D vector.

    Args:
        s: Array of shape (..., 3)

    Returns:
        Array of shape (..., 4, 4)
    """
    x, y, z = s[..., 0], s[..., 1], s[..., 2]
    zero = jnp.zeros_like(x)
    one = jnp.ones_like(x)

    row0 = jnp.stack([x, zero, zero, zero], axis=-1)
    row1 = jnp.stack([zero, y, zero, zero], axis=-1)
    row2 = jnp.stack([zero, zero, z, zero], axis=-1)
    row3 = jnp.stack([zero, zero, zero, one], axis=-1)

    return jnp.stack([row0, row1, row2, row3], axis=-2)

@jax.jit
def mmul(a, b):
    """Multiplies two 4x4 matrices. Supports batched inputs.

    Args:
        a: Array of shape (..., 4, 4)
        b: Array of shape (..., 4, 4)

    Returns:
        Array of shape (..., 4, 4)
    """
    return jnp.matmul(a, b)

@jax.jit
def mvmul(m, v):
    """Multiplies a 4x4 matrix and a 3D vector.
    The 3D vector is treated as a 4D column vector with w=1.0.
    Supports batched inputs.

    Args:
        m: Array of shape (..., 4, 4)
        v: Array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    # Append 1.0 to the vector to make it a 4D point
    ones = jnp.ones_like(v[..., :1])
    v4 = jnp.concatenate([v, ones], axis=-1)

    # Expand dimensions for matrix multiplication: (..., 4, 1)
    v4 = jnp.expand_dims(v4, axis=-1)

    # Multiply
    res4 = jnp.matmul(m, v4)

    # Squeeze the last dimension: (..., 4)
    res4 = jnp.squeeze(res4, axis=-1)

    # Divide by w to perform perspective divide
    w = res4[..., 3:4]
    w = jnp.where(w == 0.0, 1.0, w)
    res3 = res4[..., :3] / w

    return res3

@jax.jit
def mvmul_dir(m, v):
    """Multiplies a 4x4 matrix and a 3D direction vector.
    The 3D vector is treated as a 4D column vector with w=0.0 (no translation applied).
    Supports batched inputs.

    Args:
        m: Array of shape (..., 4, 4)
        v: Array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    # Append 0.0 to the vector to make it a 4D direction
    zeros = jnp.zeros_like(v[..., :1])
    v4 = jnp.concatenate([v, zeros], axis=-1)

    # Expand dimensions for matrix multiplication: (..., 4, 1)
    v4 = jnp.expand_dims(v4, axis=-1)

    # Multiply
    res4 = jnp.matmul(m, v4)

    # Squeeze the last dimension: (..., 4)
    res4 = jnp.squeeze(res4, axis=-1)

    return res4[..., :3]

# =============================================================================
# Geometry Functions (Distances and Projections)
# =============================================================================

@jax.jit
def distance_point_to_point(p1, p2):
    """Computes the distance between two 3D points. Supports batched inputs.

    Args:
        p1: Array of shape (..., 3)
        p2: Array of shape (..., 3)

    Returns:
        Array of shape (...)
    """
    return vmag(vsub(p1, p2))

@jax.jit
def distance_point_to_line(p, line_origin, line_dir):
    """Computes the shortest distance from a point to a line.

    Args:
        p: Point array of shape (..., 3)
        line_origin: Line origin array of shape (..., 3)
        line_dir: Normalized line direction array of shape (..., 3)

    Returns:
        Array of shape (...)
    """
    v = vsub(p, line_origin)
    # Projection of v onto line_dir
    # Since line_dir is normalized, the length is vdot(v, line_dir)
    proj_len = vdot(v, line_dir)
    proj_vec = vscale(line_dir, proj_len)

    # Distance is the magnitude of the rejection
    rej_vec = vsub(v, proj_vec)
    return vmag(rej_vec)

@jax.jit
def distance_point_to_plane(p, plane_origin, plane_normal):
    """Computes the shortest distance from a point to a plane.

    Args:
        p: Point array of shape (..., 3)
        plane_origin: Plane origin array of shape (..., 3)
        plane_normal: Normalized plane normal array of shape (..., 3)

    Returns:
        Array of shape (...)
    """
    v = vsub(p, plane_origin)
    # The signed distance is the dot product with the normal
    # Absolute value gives the actual distance
    return jnp.abs(vdot(v, plane_normal))

@jax.jit
def project_point_onto_plane(p, plane_origin, plane_normal):
    """Projects a point onto a plane.

    Args:
        p: Point array of shape (..., 3)
        plane_origin: Plane origin array of shape (..., 3)
        plane_normal: Normalized plane normal array of shape (..., 3)

    Returns:
        Array of shape (..., 3)
    """
    v = vsub(p, plane_origin)
    # Signed distance to plane
    dist = vdot(v, plane_normal)
    # Subtract the component along the normal
    return vsub(p, vscale(plane_normal, dist))
