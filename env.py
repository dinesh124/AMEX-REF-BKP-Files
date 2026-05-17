import jax
import jax.numpy as jnp
from flax import struct
from typing import Tuple, Optional

# Constants for static sizing
MAX_POINTS = 100
MAX_LINES = 100
VOXEL_RES = 32

@struct.dataclass
class CADState:
    """Represents the internal state of the CAD environment."""
    # 3D points (x, y, z)
    points: jnp.ndarray
    points_active: jnp.ndarray

    # Lines defined by indices of 2 points
    lines: jnp.ndarray
    lines_active: jnp.ndarray

    # Extrusion parameter (simple representation for demonstration)
    extrusion_depth: jnp.ndarray

    # Current voxel representation
    voxel_grid: jnp.ndarray

    # Step counter
    step_count: jnp.ndarray

@struct.dataclass
class EnvState:
    """EvoJAX TaskState wrapper."""
    state: CADState
    obs: jnp.ndarray
    target_voxel: jnp.ndarray

from evojax.task.base import VectorizedTask
from evojax.task.base import TaskState

class CADEnvironment(VectorizedTask):
    """EvoJAX reinforcement learning environment for CAD modeling."""
    def __init__(self, max_steps: int = 100):
        self.max_steps = max_steps

        # We need to define action space size (e.g. action_type, x, y, z, p1_idx, p2_idx, extrude_depth)
        # Action mapping:
        # [0] Action type (0: add point, 1: add line, 2: extrude, 3: finalize)
        # [1:4] Point coords (x,y,z)
        # [4:6] Line endpoints (idx1, idx2)
        # [6] Extrusion depth
        self.action_dim = 7

        # Observation space could be the flattened voxel grid or raw point/line state
        self.obs_dim = VOXEL_RES * VOXEL_RES * VOXEL_RES

        self.multi_agent_training = False

        def reset_fn(key: jnp.ndarray) -> EnvState:
            # Initialize empty CAD state
            cad_state = CADState(
                points=jnp.zeros((MAX_POINTS, 3)),
                points_active=jnp.zeros(MAX_POINTS, dtype=jnp.bool_),
                lines=jnp.zeros((MAX_LINES, 2), dtype=jnp.int32),
                lines_active=jnp.zeros(MAX_LINES, dtype=jnp.bool_),
                extrusion_depth=jnp.array(0.0),
                voxel_grid=jnp.zeros((VOXEL_RES, VOXEL_RES, VOXEL_RES)),
                step_count=jnp.array(0, dtype=jnp.int32)
            )

            # Generate a random target voxel grid (or placeholder for now)
            # In a real scenario, this might come from a dataset
            k1, k2 = jax.random.split(key)
            target_voxel = jnp.where(jax.random.uniform(k1, (VOXEL_RES, VOXEL_RES, VOXEL_RES)) > 0.8, 1.0, 0.0)

            # Initial observation is empty voxel grid
            obs = cad_state.voxel_grid.flatten()

            return EnvState(state=cad_state, obs=obs, target_voxel=target_voxel)

        def step_fn(state: EnvState, action: jnp.ndarray) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray]:
            action_type = jnp.round(action[0]).astype(jnp.int32)

            # Action 0: Add Point
            def add_point(cad_state):
                # Find first inactive point
                idx = jnp.argmin(cad_state.points_active)
                # Only add if there is space
                can_add = ~cad_state.points_active[idx]

                new_points = jnp.where(
                    (jnp.arange(MAX_POINTS) == idx)[:, None] & can_add,
                    action[1:4],
                    cad_state.points
                )
                new_active = jnp.where(
                    jnp.arange(MAX_POINTS) == idx,
                    can_add | cad_state.points_active,
                    cad_state.points_active
                )
                return cad_state.replace(points=new_points, points_active=new_active)

            # Action 1: Add Line
            def add_line(cad_state):
                idx = jnp.argmin(cad_state.lines_active)
                can_add = ~cad_state.lines_active[idx]

                # Extract indices and clip them to be safe
                p1_idx = jnp.clip(jnp.round(action[4]).astype(jnp.int32), 0, MAX_POINTS - 1)
                p2_idx = jnp.clip(jnp.round(action[5]).astype(jnp.int32), 0, MAX_POINTS - 1)

                new_lines = jnp.where(
                    (jnp.arange(MAX_LINES) == idx)[:, None] & can_add,
                    jnp.array([p1_idx, p2_idx]),
                    cad_state.lines
                )
                new_active = jnp.where(
                    jnp.arange(MAX_LINES) == idx,
                    can_add | cad_state.lines_active,
                    cad_state.lines_active
                )
                return cad_state.replace(lines=new_lines, lines_active=new_active)

            # Action 2: Extrude
            def extrude(cad_state):
                return cad_state.replace(extrusion_depth=action[6])

            # Default: Do nothing
            def do_nothing(cad_state):
                return cad_state

            # Switch based on action type
            new_cad_state = jax.lax.switch(
                action_type,
                [add_point, add_line, extrude],
                state.state
            )

            # --- Mock SDF to Voxel Logic ---
            # In a real implementation, you would evaluate the SDF of the points/lines/extrusion
            # over a grid here. For the placeholder, we'll just randomly flip a few voxels
            # based on the extrusion depth as a mock transformation.
            mock_voxel_update = jax.random.uniform(jax.random.PRNGKey(new_cad_state.step_count), (VOXEL_RES, VOXEL_RES, VOXEL_RES))
            new_voxel_grid = jnp.where(
                mock_voxel_update < jnp.abs(new_cad_state.extrusion_depth) * 0.1,
                1.0,
                new_cad_state.voxel_grid
            )
            new_cad_state = new_cad_state.replace(voxel_grid=new_voxel_grid)

            # Update step count
            new_cad_state = new_cad_state.replace(step_count=new_cad_state.step_count + 1)

            # --- Reward Calculation (IoU) ---
            done = new_cad_state.step_count >= self.max_steps

            intersection = jnp.sum(new_cad_state.voxel_grid * state.target_voxel)
            union = jnp.sum(new_cad_state.voxel_grid) + jnp.sum(state.target_voxel) - intersection

            # Avoid division by zero
            iou = jnp.where(union > 0, intersection / union, 0.0)

            # Reward is only given at the end of the episode
            reward = jnp.where(done, iou, 0.0)

            new_state = state.replace(
                state=new_cad_state,
                obs=new_cad_state.voxel_grid.flatten()
            )

            return new_state, reward, done

        self._reset_fn = jax.jit(jax.vmap(reset_fn))
        self._step_fn = jax.jit(jax.vmap(step_fn))

    def reset(self, key: jnp.ndarray) -> EnvState:
        return self._reset_fn(key)

    def step(self, state: EnvState, action: jnp.ndarray) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray]:
        return self._step_fn(state, action)
