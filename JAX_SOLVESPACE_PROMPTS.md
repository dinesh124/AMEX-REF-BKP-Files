# Parallel Prompts for Rebuilding Solvespace in JAX

The following prompts are designed to be given to independent AI sessions to concurrently build the Solvespace CAD kernel in pure JAX. The end goal is to use this kernel as a massive parallel environment in EvoJAX.

Each AI session should be given **Context Prompt 0** along with their specific **Module Prompt**.

---

## Prompt 0: Universal Context (Give to ALL sessions)
**Context:**
You are building a pure JAX implementation of the Solvespace CAD kernel from scratch. This system will be used as a reinforcement learning environment in EvoJAX, meaning it must run entirely on GPUs/TPUs, process batches of data in parallel, and be compatible with `jax.jit` and `jax.vmap`.
**Strict Constraints:**
1. **No side effects:** All functions must be pure.
2. **JAX primitives only:** Use `jax.numpy` and `jax.lax`. Do not use standard python `if/else` or `for/while` loops on dynamic data; use `jax.lax.cond`, `jax.lax.scan`, and `jax.lax.while_loop`.
3. **Static shapes:** Arrays must have fixed static shapes. Use boolean masking for dynamic concepts (e.g., if a sketch has a variable number of lines, allocate a fixed array of max lines and use a boolean `active` mask).
4. **PyTrees:** Use `flax.struct.dataclass` or namedtuples to represent complex state.

---

## Prompt 1: Core Mathematics (`jax_cad/math.py`)
**Task:** Implement the foundational 3D mathematics module.
**Requirements:**
1. Implement vectorized operations for 3D vectors (`jnp.array` of shape `(..., 3)`).
2. Implement Quaternions for 3D rotations, including quaternion multiplication, normalization, and converting to/from 4x4 transformation matrices.
3. Implement 4x4 transformation matrices (translation, rotation, scaling) and matrix-vector multiplication.
4. Implement functions for distances (point-to-point, point-to-line, point-to-plane) and projections (projecting a point onto a plane).
**Output:** A python file `math.py` with heavily documented, `@jax.jit` compatible functions.

---

## Prompt 2: Entity & State Management (`jax_cad/entities.py`)
**Task:** Design the JAX-compatible data structures (PyTrees) that hold the state of a CAD model.
**Requirements:**
1. Define a `SketchState` PyTree using `flax.struct.dataclass` that holds arrays for Points, Lines, Circles, Arcs, and Workplanes.
2. Because JAX requires static shapes, use fixed-size arrays (e.g., `points` array of shape `(MAX_POINTS, 3)`) and an integer counter (or boolean masks) to track how many entities are active.
3. Write pure functions to add an entity to the state (e.g., `add_point(state, x, y, z) -> new_state`). Remember to handle the fixed-size array logic using `jax.lax.dynamic_update_slice`.
4. Define a `ConstraintState` PyTree to hold constraints between entities (e.g., pairs of indices representing a distance constraint).
**Output:** A python file `entities.py` containing the data classes and state-manipulation functions.

---

## Prompt 3: Geometric Constraint Solver (`jax_cad/solver.py`)
**Task:** Implement the constraint solver, which is the heart of Solvespace.
**Requirements:**
1. You will receive a state containing geometric parameters (e.g., an array of point coordinates) and an array of active constraints (Distance, Coincident, Parallel, Perpendicular).
2. Implement a function `compute_error(params, constraints)` that calculates the residual error for all active constraints given the current geometry parameters.
3. Implement a Newton-Raphson (or Levenberg-Marquardt) solver using `jax.lax.while_loop`.
4. The solver should use `jax.jacfwd` or `jax.jacrev` to compute the Jacobian of the `compute_error` function with respect to the `params`.
5. Update the parameters iteratively until the error falls below a tolerance, or a max iteration count is reached.
**Output:** A python file `solver.py` that can take a corrupted sketch state and solve for the correct geometry.

---

## Prompt 4: Curves and Surfaces (`jax_cad/nurbs.py`)
**Task:** Implement parametric curves and surfaces (B-Splines/NURBS) in JAX.
**Requirements:**
1. Implement a vectorized function to evaluate a 3D point on a B-Spline curve given a parameter `t`, an array of control points, an array of knots, and a degree. Use Cox-de Boor recursion algorithm, modified for JAX (e.g., unrolled or using `jax.lax.scan`).
2. Implement the evaluation of NURBS surfaces given parameters `(u, v)`.
3. The functions must be able to process a batch of `t` or `(u,v)` coordinates simultaneously.
**Output:** A python file `nurbs.py` with curve and surface evaluation functions.

---

## Prompt 5: 3D Boolean Engine via Signed Distance Fields (`jax_cad/boolean.py`)
**Task:** Implement 3D boolean operations. Since explicit meshes (B-Rep) are incredibly difficult to handle dynamically in pure JAX, you will implement an Implicit Geometry (Signed Distance Field / SDF) approach.
**Requirements:**
1. Implement basic primitive SDF functions: Sphere, Box, Cylinder, Torus. These functions take a 3D coordinate `(x, y, z)` and return the distance to the surface.
2. Implement 3D boolean operations on SDFs: Union (`jnp.minimum`), Intersection (`jnp.maximum`), and Difference (`jnp.maximum(d1, -d2)`).
3. Implement an Extrusion function that takes a 2D SDF (from a sketch) and extrudes it into a 3D SDF along an axis.
4. Implement a function to evaluate an SDF over a 3D Voxel Grid to extract a discrete representation of the final shape.
**Output:** A python file `boolean.py` containing the SDF primitives and operations.

---

## Prompt 6: EvoJAX Environment Integration (`jax_cad/env.py`)
**Task:** Create the RL environment wrapper for EvoJAX.
**Requirements:**
1. Define a class inheriting from EvoJAX's environment base class.
2. Implement the `reset(rng)` function to initialize a clean CAD state.
3. Implement the `step(state, action)` function. Actions should correspond to CAD operations (e.g., place point, extrude, apply constraint).
4. Implement a reward function: e.g., the agent generates a 3D voxel grid (using the SDF module), and the reward is the Intersection over Union (IoU) with a target voxel grid.
5. Ensure `reset` and `step` use `@jax.vmap` internally to handle massive batched execution.
**Output:** A python file `env.py` containing the complete reinforcement learning environment.
