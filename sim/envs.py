"""Gymnasium environments: the Voliro T + 2-link arm learning block tasks.

Tasks
  reach : move the end-effector tip to a random 3D goal point (green sphere).
  push  : push a 4 cm block onto a random floor target (green disc).
  pick  : (stretch, gripper) grasp the block and lift it to a random 3D goal above the floor (green sphere).
End effectors: "paddle", "hook", "gripper" (gripper adds one action: finger opening).

Action (all in [-1, 1], scaled by ACT_VEL): velocity commands for
  [drone x, drone y, drone z, drone yaw, shoulder q1, elbow q2] (+ [gripper opening] for the gripper).
  Pitch and roll are held level. Commands are integrated into position targets (like servo velocity mode);
  the target may lead the measured position by at most MAX_LEAD so it cannot "wind up" while blocked.
Observation (float32, meters / radians / per second):
  drone pos (3), cos/sin yaw (2), q1, q2 (2), velocities of x,y,z,yaw,q1,q2 (6), tip pos (3), goal (3), goal - tip (3)
  push adds: block pos (3), block lin. vel (3), block - tip (3), goal - block (3)
  gripper adds: finger opening (1)
Reward (dense):
  reach: -|tip - goal|                                   success: |tip - goal| < 3 cm
  push : -(|block - goal|_xy + 0.5 |tip - block|)        success: |block - goal|_xy < 4 cm
  pick : -(|block - goal| + 0.5 |tip - block|)           success: |block - goal| < 4 cm (3D)
  both: -0.01 |a|^2 ; +10 and episode ends on success.
"""
import math

import gymnasium as gym
import mujoco
import numpy as np

from sim.drone_arm import DT, GRIP_OPEN, LIMITS, SHOULDER, DroneArmSim

ACT_VEL = np.array([0.5, 0.5, 0.4, 1.0, 2.5, 2.5])           # m/s, rad/s at |a| = 1
MAX_LEAD = np.array([0.05, 0.05, 0.05, 0.15, 0.3, 0.3])       # max target lead over measured position
ENV_LIMITS = np.array([(-0.5, 1.3), (-0.7, 0.7), (0.30, 0.80), (-1.3, 1.3),
                       tuple(LIMITS[6]), tuple(LIMITS[7])])
CTRL_IDX = [0, 1, 2, 3, 6, 7]                                 # which of the sim's 8 joints the policy moves
TASKS = ("reach", "push", "pick")


class DroneArmEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": int(round(1 / DT))}

    def __init__(self, task="reach", ee="paddle", max_steps=None, render_mode=None,
                 success_bonus=10.0, push_reach_w=0.5, hover_jitter=0.0, block_mass=None,
                 block_friction=None, obs_noise=0.0, obs_mode="full"):
        """obs_mode: "full" (default, the observation described at the top of this file) or "relative" (push/pick
        only, observation ablation 2026-12): no absolute positions, only cos/sin yaw (2), q1 q2 (2), the 6 velocities,
        block velocity (3), block - tip (3) and goal - block (3) = 19 entries (+1 finger opening for the gripper).
        Robustness options (all off by default, used only for testing):
        hover_jitter: std (m) of a slow random drift added to the drone position targets (tau 0.5 s), like a real
                      drone's hover error (Voliro T spec: +-2 cm interaction accuracy).
        block_mass (kg), block_friction (sliding coefficient): override the block's 0.05 kg / 0.6.
        obs_noise: std of Gaussian noise added to every observation entry (m, rad, m/s...)."""
        assert task in TASKS, task
        self.task, self.ee, self.render_mode = task, ee, render_mode
        self.max_steps = max_steps or {"reach": 150, "push": 300, "pick": 300}[task]
        self.has_block = task in ("push", "pick")
        self.success_bonus, self.push_reach_w = success_bonus, push_reach_w
        self.hover_jitter, self.obs_noise = hover_jitter, obs_noise
        self.jitter = np.zeros(3)
        blocks = ((0.4, 0.0),) if self.has_block else ()
        self.sim = DroneArmSim(ee=ee, blocks=blocks, target=(0.6, 0.0))
        m = self.sim.model
        self.has_grip = ee == "gripper"
        n_act = 7 if self.has_grip else 6
        self.action_space = gym.spaces.Box(-1.0, 1.0, (n_act,), np.float32)
        assert obs_mode in ("full", "relative") and (obs_mode == "full" or self.has_block), obs_mode
        self.obs_mode = obs_mode
        n_obs = (22 + (12 if self.has_block else 0) if obs_mode == "full" else 19) + (1 if self.has_grip else 0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        self.goal_site = m.site("goal").id
        self.target_geom = m.geom("target").id
        if self.has_block:
            jid = m.body("block0").jntadr[0]
            self.block_qadr, self.block_dadr = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
            self.block_body = m.body("block0").id
            bg = m.body_geomadr[self.block_body]
            if block_mass is not None:   # scale inertia with mass, then recompute derived constants
                k = block_mass / m.body_mass[self.block_body]
                m.body_mass[self.block_body] = block_mass
                m.body_inertia[self.block_body] *= k
                mujoco.mj_setConst(m, self.sim.data)
            if block_friction is not None:
                m.geom_friction[bg, 0] = block_friction
        if self.has_grip:
            self.finger_qadr = m.joint("finger_l").qposadr[0]
        self._renderer = None
        self.goal = np.zeros(3)
        self.steps = 0

    # ---------- helpers ----------
    def _sim_q6(self):
        return self.sim.q()[CTRL_IDX]

    def block(self):
        return self.sim.data.xpos[self.block_body].copy()

    def _obs(self):
        d, q, qd = self.sim.data, self.sim.q(), self.sim.qd()
        tip = self.sim.tip_world()
        if self.obs_mode == "relative":
            b = self.block()
            parts = [[math.cos(q[3]), math.sin(q[3])], q[6:8], qd[CTRL_IDX],
                     d.qvel[self.block_dadr:self.block_dadr + 3], b - tip, self.goal - b]
        else:
            parts = [q[:3], [math.cos(q[3]), math.sin(q[3])], q[6:8], qd[CTRL_IDX], tip, self.goal, self.goal - tip]
        if self.has_block and self.obs_mode == "full":
            b = self.block()
            bv = d.qvel[self.block_dadr:self.block_dadr + 3]
            parts += [b, bv, b - tip, self.goal - b]
        if self.has_grip:
            parts += [[d.qpos[self.finger_qadr]]]
        o = np.concatenate(parts)
        if self.obs_noise > 0:
            o = o + self.np_random.normal(0.0, self.obs_noise, o.shape)
        return o.astype(np.float32)

    def _dists(self):
        tip = self.sim.tip_world()
        if self.task == "reach":
            return {"d_goal": float(np.linalg.norm(tip - self.goal))}
        b = self.block()
        dg = (b - self.goal)[:2] if self.task == "push" else b - self.goal
        return {"d_goal": float(np.linalg.norm(dg)), "d_tip": float(np.linalg.norm(b - tip)),
                "lift": float(b[2] - 0.02)}

    # ---------- gym API ----------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r = self.np_random
        s = self.sim
        s.reset()
        start = s.home.copy()
        start[:4] = [r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1), r.uniform(0.45, 0.60), r.uniform(-0.2, 0.2)]
        for adr, v in zip(s.qadr, start):
            s.data.qpos[adr] = v
        s.target = start.copy()
        self.nominal = start.copy()            # the policy's own position targets (jitter is added on top)
        self.jitter = np.zeros(3)
        s.data.ctrl[:8] = start
        if self.task == "reach":
            self.goal = np.array([r.uniform(0.10, 0.80), r.uniform(-0.40, 0.40), r.uniform(0.05, 0.50)])
            s.model.site_pos[self.goal_site] = self.goal
            s.model.geom_pos[self.target_geom] = (0, 0, -1)          # hide the floor disc
        else:
            b = np.array([r.uniform(0.30, 0.55), r.uniform(-0.20, 0.20), 0.02])
            a, dist = r.uniform(-math.pi / 4, math.pi / 4), r.uniform(0.12, 0.25)
            self.goal = b + np.array([dist * math.cos(a), dist * math.sin(a), 0.0])
            qa = self.block_qadr
            s.data.qpos[qa:qa + 3] = b
            s.data.qpos[qa + 3:qa + 7] = (1, 0, 0, 0)
            s.data.qvel[self.block_dadr:self.block_dadr + 6] = 0
            s.model.geom_pos[self.target_geom] = (self.goal[0], self.goal[1], 0.0008)
            s.model.site_pos[self.goal_site] = (0, 0, -1)               # hide the sphere
            if self.task == "pick":                                     # goal in the air above/near the block
                self.goal = b + np.array([r.uniform(-0.08, 0.08), r.uniform(-0.08, 0.08), r.uniform(0.08, 0.22)])
                s.model.site_pos[self.goal_site] = self.goal
                s.model.geom_pos[self.target_geom] = (self.goal[0], self.goal[1], 0.0008)  # shadow marker
        if self.has_grip:
            s.grip = GRIP_OPEN
        mujoco.mj_forward(s.model, s.data)
        self.steps = 0
        return self._obs(), self._dists()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        s = self.sim
        q6 = self._sim_q6()
        tgt6 = self.nominal[CTRL_IDX] + a[:6] * ACT_VEL * DT
        tgt6 = np.clip(tgt6, q6 - MAX_LEAD, q6 + MAX_LEAD)
        tgt6 = np.clip(tgt6, ENV_LIMITS[:, 0], ENV_LIMITS[:, 1])
        tgt = self.nominal.copy()
        tgt[CTRL_IDX] = tgt6
        tgt[4:6] = 0.0
        self.nominal = tgt.copy()
        if self.hover_jitter > 0:              # Ornstein-Uhlenbeck drift, stationary std = hover_jitter
            tau = 0.5
            self.jitter += -self.jitter * DT / tau + self.hover_jitter * math.sqrt(2 * DT / tau) * self.np_random.normal(size=3)
            tgt = tgt.copy()
            tgt[:3] += self.jitter
        if self.has_grip:
            s.grip = float(np.clip(s.grip + a[6] * 0.15 * DT, 0.0, GRIP_OPEN))
        s.step_targets(tgt)
        self.steps += 1
        info = self._dists()
        if self.task == "reach":
            reward = -info["d_goal"]
            success = info["d_goal"] < 0.03
        else:
            reward = -(info["d_goal"] + self.push_reach_w * info["d_tip"])
            success = info["d_goal"] < 0.04
        reward -= 0.01 * float(np.sum(a ** 2))
        if success:
            reward += self.success_bonus
        info["is_success"] = bool(success)
        truncated = self.steps >= self.max_steps
        return self._obs(), float(reward), bool(success), truncated, info

    def render(self, width=640, height=480):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.sim.model, height, width)
            self._cam = mujoco.MjvCamera()
            self._cam.azimuth, self._cam.elevation, self._cam.distance = 135, -25, 1.6
        drone = self.sim.data.xpos[self.sim.drone_id]
        focus = self.goal if self.task == "reach" else self.block()
        self._cam.lookat[:] = 0.5 * (drone + focus)
        self._renderer.update_scene(self.sim.data, self._cam)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


gym.register("DroneArm-v0", entry_point="sim.envs:DroneArmEnv")
