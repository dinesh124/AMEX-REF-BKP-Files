# JAX Solvespace Kernel Architecture

To rebuild the Solvespace CAD kernel in pure JAX for EvoJAX, the system must be highly parallelizable, differentiable (where applicable), and strictly use pure functions. The architecture is broken down into the following independent modules, which can be developed in parallel:

## 1. Core Mathematics and Utilities (`jax_cad.math`)
Provides the foundational linear algebra and geometric primitives.
- **Components:** 3D Vectors, Quaternions, 4x4 Transformation Matrices.
- **Operations:** Dot/cross products, normalization, quaternion multiplication, matrix-vector multiplication, rotation matrices.
- **JAX specifics:** Must use `jax.numpy` and be `@jax.jit` compatible.

## 2. Parameter and Entity Management (`jax_cad.entities`)
Defines the state of the CAD sketch/model using JAX PyTrees.
- **Components:** Points, Lines, Circles, Arcs, Planes, and Workplanes.
- **State Representation:** A unified state dictionary or `flax.struct` containing arrays of parameters (e.g., an array of shape `(N, 3)` for N points).
- **Operations:** Functions to extract coordinates from entity IDs.

## 3. Geometric Constraint Solver (`jax_cad.solver`)
The heart of the 2D/3D sketcher. Solves a system of equations to satisfy constraints.
- **Components:** Constraint definitions (Distance, Coincident, Parallel, Perpendicular, Angle, Point-on-line).
- **Core Engine:** A Newton-Raphson or Levenberg-Marquardt solver implemented using `jax.lax.while_loop`.
- **JAX specifics:** Uses `jax.jacfwd` or `jax.jacrev` to compute the Jacobian of the constraint error functions with respect to the entity parameters.

## 4. Curves and Surfaces (NURBS) (`jax_cad.nurbs`)
Handles parametric curves and surfaces.
- **Components:** Bezier curves, B-Splines, NURBS surfaces.
- **Operations:** Evaluation of points on curves/surfaces given parameters `(u, v)`, derivative evaluation.
- **JAX specifics:** Heavy use of vectorized polynomial evaluation and De Boor's algorithm.

## 5. 3D Boolean Engine (CSG / B-Rep) (`jax_cad.boolean`)
Handles 3D solid modeling operations.
- **Components:** Mesh data structures (Vertices, Edges, Faces).
- **Operations:** Extrusion (2D sketch to 3D mesh), Revolution, Boolean Union, Intersection, Difference.
- **JAX specifics:** This is the hardest to vectorize. Will likely require a fixed-size buffer approach for faces/edges and masking to represent the active topology, or an implicit signed distance field (SDF) representation as a differentiable alternative to explicit meshes.

## 6. EvoJAX Environment Wrapper (`jax_cad.env`)
The reinforcement learning interface for EvoJAX.
- **Components:** `reset` and `step` functions.
- **State:** The current geometric parameters, active constraints, and current 3D representation (e.g., a voxel grid or SDF).
- **Actions:** Discrete/continuous actions to add points, apply constraints, or execute extrusions.
- **Reward:** Intersection over Union (IoU) or Chamfer distance between the generated 3D shape and a target 3D shape.
