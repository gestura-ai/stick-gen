import jax.numpy as jnp
from brax.envs.base import PipelineEnv, State
from brax.io import mjcf

# Torso and four limbs in the x-z plane: the root can slide along x and z and
# turn about y, and every joint turns about y.
_STICK_FIGURE_XML = """
<mujoco model="stick_figure">
  <compiler angle="degree" inertiafromgeom="true"/>
  <option timestep="0.005" gravity="0 0 -9.8"/>
  <default>
    <joint type="hinge" axis="0 1 0" limited="true" armature="0.1" damping="1"/>
    <geom type="capsule" contype="0" conaffinity="1" condim="3" friction="1 0.005 0.0001"/>
    <motor ctrllimited="true" ctrlrange="-1 1"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="20 20 0.1" contype="1" conaffinity="0"/>
    <body name="torso" pos="0 0 1.0">
      <joint name="root_x" type="slide" axis="1 0 0" limited="false" armature="0" damping="0"/>
      <joint name="root_z" type="slide" axis="0 0 1" limited="false" armature="0" damping="0"/>
      <joint name="root_y" type="hinge" axis="0 1 0" limited="false" armature="0" damping="0"/>
      <geom name="torso" fromto="0 0 -0.15 0 0 0.15" size="0.15" mass="10"/>
      <body name="l_thigh" pos="-0.2 0 -0.3">
        <joint name="l_hip" range="-130 130"/>
        <geom name="l_thigh" fromto="0 0 -0.1 0 0 -0.4" size="0.1" mass="3"/>
      </body>
      <body name="r_thigh" pos="0.2 0 -0.3">
        <joint name="r_hip" range="-130 130"/>
        <geom name="r_thigh" fromto="0 0 -0.1 0 0 -0.4" size="0.1" mass="3"/>
      </body>
      <body name="l_arm" pos="-0.25 0 0.2">
        <joint name="l_shoulder" range="-180 180"/>
        <geom name="l_arm" fromto="0 0 -0.08 0 0 -0.42" size="0.08" mass="2"/>
      </body>
      <body name="r_arm" pos="0.25 0 0.2">
        <joint name="r_shoulder" range="-180 180"/>
        <geom name="r_arm" fromto="0 0 -0.08 0 0 -0.42" size="0.08" mass="2"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="l_hip" joint="l_hip" gear="100"/>
    <motor name="r_hip" joint="r_hip" gear="100"/>
    <motor name="l_shoulder" joint="l_shoulder" gear="50"/>
    <motor name="r_shoulder" joint="r_shoulder" gear="50"/>
  </actuator>
</mujoco>
"""


class StickFigureEnv(PipelineEnv):
    """
    A 2D stick figure environment for Brax 0.10 and later.

    Represents a 5-segment body:
    - Torso (Root)
    - Left Leg, Right Leg
    - Left Arm, Right Arm

    Restricted to the x-z plane.
    """

    def __init__(self, backend="positional"):
        # 4 simulation steps of 5 ms per env step: dt = 0.02 s
        super().__init__(sys=mjcf.loads(_STICK_FIGURE_XML), backend=backend, n_frames=4)

    def reset(self, rng):
        # rng is part of the Brax interface; the start pose is always the same
        pipeline_state = self.pipeline_init(
            self.sys.init_q, jnp.zeros(self.sys.qd_size())
        )
        reward, done = jnp.zeros(2)
        return State(pipeline_state, self._get_obs(pipeline_state), reward, done, {})

    def step(self, state, action):
        pipeline_state = self.pipeline_step(state.pipeline_state, action)

        # Simple reward for upright posture (z-axis of torso)
        # In a real training scenario, this would be the difference
        # between simulated pose and target pose.
        reward = pipeline_state.x.pos[0, 2]  # Maximize height (keep standing)

        return state.replace(
            pipeline_state=pipeline_state,
            obs=self._get_obs(pipeline_state),
            reward=reward,
        )

    def _get_obs(self, pipeline_state):
        """Observe body position and velocities."""
        x, xd = pipeline_state.x, pipeline_state.xd
        return jnp.concatenate(
            [x.pos.ravel(), x.rot.ravel(), xd.vel.ravel(), xd.ang.ravel()]
        )
