"""Scripted (non-learning) baseline for the DroneArmEnv tasks.

It uses privileged state (exact block and goal positions) and simple geometry:
- the arm is set with analytic IK (arm_ik) to a fixed shape,
- the drone moves so the measured tip goes where it should (closed loop on the tip error),
- push: yaw the drone to face the push direction, put the tip behind the block, lower it, push through.
Outputs the same normalized velocity actions a policy would, so it runs through the same env.
"""
import math

import numpy as np

from sim.drone_arm import SHOULDER, arm_ik
from sim.envs import ACT_VEL, CTRL_IDX

K_POS, K_YAW, K_ARM = 4.0, 3.0, 6.0


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class ScriptedPolicy:
    def __init__(self, env):
        self.env = env.unwrapped if hasattr(env, "unwrapped") else env
        self.phase = 0

    def _act(self, tip_des, yaw_des, arm_fd, grip=-1.0):
        """Velocity action that moves the tip toward tip_des with arm shape (forward, down) from the shoulder."""
        e = self.env
        q = e.sim.q()
        tip = e.sim.tip_world()
        q1, q2 = arm_ik(*arm_fd)
        des = np.zeros(6)
        des[:3] = (tip_des - tip) * K_POS
        des[3] = _wrap(yaw_des - q[3]) * K_YAW
        des[4:6] = (np.array([q1, q2]) - q[6:8]) * K_ARM
        a = np.clip(des / ACT_VEL, -1, 1)
        if e.has_grip:
            a = np.append(a, grip)                     # -1 closes, +1 opens (closed = small pusher)
        return a

    def __call__(self, obs=None):
        e = self.env
        if e.steps == 0:
            self.phase = 0
        if e.task == "reach":
            g = e.goal
            z_drone = float(np.clip(g[2] + 0.30, 0.30, 0.80))
            down = (z_drone + SHOULDER[2]) - g[2]
            fwd = math.sqrt(max(0.32 ** 2 - down ** 2, 0.01))
            yaw = math.atan2(g[1] - e.sim.q()[1], g[0] - e.sim.q()[0]) if fwd > 0.15 else 0.0
            yaw = float(np.clip(yaw, -0.6, 0.6))
            return self._act(g, yaw, (fwd, down))
        if e.task == "pick":
            return self._pick()
        # push
        b, g = e.block(), e.goal
        u = (g - b)[:2]
        dist = np.linalg.norm(u)
        u = u / max(dist, 1e-6)
        yaw = math.atan2(u[1], u[0])
        u3 = np.array([u[0], u[1], 0.0])
        behind = b - u3 * 0.065
        tip = e.sim.tip_world()
        arm = (0.09, 0.29)
        if self.phase == 0:                            # above the pre-push point
            p = behind + np.array([0, 0, 0.08])
            if np.linalg.norm(tip - p) < 0.025 and abs(_wrap(yaw - e.sim.q()[3])) < 0.1:
                self.phase = 1
            return self._act(p, yaw, arm)
        if self.phase == 1:                            # lower behind the block
            p = behind + np.array([0, 0, 0.005])
            if abs(tip[2] - p[2]) < 0.015:
                self.phase = 2
            return self._act(p, yaw, arm)
        # push through the block center, re-aimed every step at the current block -> goal line
        rel = (tip - b)[:2]
        lateral = abs(rel[0] * u[1] - rel[1] * u[0])   # tip distance from the push line
        if lateral > 0.03 or float(rel @ u) > 0.0:     # slipped off the block: back off and re-approach
            self.phase = 0
        along = float(rel @ u)
        p_line = b + u3 * along                        # tip projected onto the block -> goal line
        p_cmd = p_line + u3 * 0.03                     # keep advancing 3 cm ahead: steady push
        p_cmd[2] = b[2] - 0.015                        # tip low, below the block's center
        return self._act(p_cmd, yaw, arm)


    def _pick(self):
        """Gripper only: hover above the block (open), descend, close, carry the block to the 3D goal."""
        e = self.env
        b, g, tip = e.block(), e.goal, e.sim.tip_world()
        arm = (0.06, 0.32)
        if self.phase == 0:
            p = b + np.array([0, 0, 0.10])
            if np.linalg.norm(tip - p) < 0.02:
                self.phase = 1
            return self._act(p, 0.0, arm, grip=1.0)
        if self.phase == 1:
            p = b + np.array([0, 0, 0.015])
            if np.linalg.norm(tip - p) < 0.012:
                self.phase, self.t_close = 2, e.steps
            return self._act(p, 0.0, arm, grip=1.0)
        if self.phase == 2:                                # close and wait
            if e.steps - self.t_close > 20:
                self.phase = 3
            return self._act(b + np.array([0, 0, 0.015]), 0.0, arm, grip=-1.0)
        off = tip - b                                      # carry: move the tip so the block goes to the goal
        p = g + off
        p_cmd = tip + np.clip(p - tip, -0.04, 0.04)
        return self._act(p_cmd, 0.0, arm, grip=-1.0)


def evaluate(env, policy, n=50, seed=0):
    succ, final = [], []
    for k in range(n):
        obs, info = env.reset(seed=seed + k)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            done = term or trunc
        succ.append(info["is_success"])
        final.append(info["d_goal"])
    return float(np.mean(succ)), float(np.mean(final))
