r"""Builds ME4452_Push_Paddle_RL.ipynb (the presentable one-file walkthrough of this repo) and runs it.

    .venv\Scripts\python.exe -m pip install nbformat nbclient ipykernel
    .venv\Scripts\python.exe tools\build_notebook.py          # writes and executes the notebook (~5 min)
Edit the cell text below, not the .ipynb, then rebuild.
"""
import pathlib
import sys

import nbformat as nbf
from nbclient import NotebookClient

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "ME4452_Push_Paddle_RL.ipynb"
cells = []


def md(s):
    cells.append(nbf.v4.new_markdown_cell(s.strip()))


def code(s):
    cells.append(nbf.v4.new_code_cell(s.strip()))


md(r"""
# Learning Aerial Manipulation: block pushing with a drone-mounted arm

**ME 4452 final project** (Luis Scheibe, Eric Decasper, Anthony Angone)

A Voliro T drone carries a 2-link arm (links 14.3 cm and 24.5 cm) with a flat paddle. The task is to **push a 4 cm block
until it is within 4 cm of a target, in 6 s**. We compare:

* a **scripted controller** (hand-written proportional control), and
* **PPO** (reinforcement learning) with two state versions: the full 34-entry state and a relative-only 19-entry state,

first with a still drone, then with simulated **hover drift**.

This notebook puts the project's important code in one place, in the order it runs:

| Part | What it does |
|---|---|
| 1 | Set up and look at the simulated robot |
| 2 | The push environment: state, action, reward |
| 3 | The scripted baseline |
| 4 | PPO training (settings and validation curves) |
| 5 | Test results on 100 unseen episodes |
| 6 | Robustness to hover drift |
| 7 | Video: scripted vs PPO under drift |

The trained policies are saved in `runs/`, so everything runs in a few minutes without retraining.
The MuJoCo model itself (`sim/drone_arm.py`, about 375 lines of geometry and joints) is imported, not copied here.
""")

md(r"""
## 1. Setup and the simulated robot

`DroneArmSim` builds the MuJoCo model in code: a drone body that moves in x, y, z and yaw, and a 2-link arm under its nose.
One control step is 0.02 s (50 Hz); the physics runs 10 substeps per control step.
""")
code(r"""
import math, json, pathlib, sys, time
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import mujoco
from IPython.display import Markdown, Video, display

ROOT = pathlib.Path.cwd()                      # run the notebook from the repository folder
sys.path.insert(0, str(ROOT))
from sim.drone_arm import DT, LIMITS, L1, L2, DroneArmSim, arm_ik

print(f"control step {DT} s, arm links L1 = {L1} m, L2 = {L2} m")
""")

md(r"""
## 2. The push environment

Every episode starts from a new random layout: drone position and heading, block position, and a target 12-25 cm away.

**Action (6 numbers in [-1, 1])**: velocity commands for drone x, y, z, yaw and the two arm joints.
Each is multiplied by a maximum speed (`ACT_VEL`) and added to a position target, like a servo in velocity mode.

**State.** The *full* state (34 entries) has absolute positions. The *relative* state (19 entries) keeps only what the push needs:

$$ s = [\cos\psi,\ \sin\psi,\ \theta_1,\ \theta_2,\ \dot x_d,\ \dot y_d,\ \dot z_d,\ \dot\psi,\ \dot\theta_1,\ \dot\theta_2,\ v_b,\ p_b - p_e,\ p_g - p_b]^T $$

(heading, arm angles, the 6 velocities, block velocity, tip-to-block and block-to-target vectors).

**Reward** after every step:

$$ r_t = -\lVert p_b - p_g\rVert_{xy} - 0.5\,\lVert p_b - p_e\rVert - 0.01\,\lVert a_t\rVert^2 + 10\cdot\mathbb{1}_{\text{success}} $$

The reward is negative until the block reaches the target, so finishing sooner gives a higher total.

**Hover drift** (robustness test only): a slow random offset is added to the drone's position target.
""")
code(r"""
ACT_VEL  = np.array([0.5, 0.5, 0.4, 1.0, 2.5, 2.5])          # max speed per action (m/s, rad/s)
MAX_LEAD = np.array([0.05, 0.05, 0.05, 0.15, 0.3, 0.3])      # target may lead the real position by at most this
ENV_LIMITS = np.array([(-0.5, 1.3), (-0.7, 0.7), (0.30, 0.80), (-1.3, 1.3), tuple(LIMITS[6]), tuple(LIMITS[7])])
CTRL = [0, 1, 2, 3, 6, 7]                                      # moved joints: x, y, z, yaw, shoulder, elbow


class PushEnv(gym.Env):
    def __init__(self, obs_mode="relative", hover_drift=0.0, max_steps=300):
        self.sim = DroneArmSim(ee="paddle", blocks=((0.4, 0.0),), target=(0.6, 0.0))
        m = self.sim.model
        self.obs_mode, self.hover_drift, self.max_steps = obs_mode, hover_drift, max_steps
        self.action_space = gym.spaces.Box(-1.0, 1.0, (6,), np.float32)
        n_obs = 19 if obs_mode == "relative" else 34
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (n_obs,), np.float32)
        jid = m.body("block0").jntadr[0]
        self.block_q, self.block_v = m.jnt_qposadr[jid], m.jnt_dofadr[jid]
        self.block_body = m.body("block0").id
        self.goal_site, self.target_geom = m.site("goal").id, m.geom("target").id
        self.renderer, self.steps = None, 0

    def block(self):
        return self.sim.data.xpos[self.block_body].copy()

    def _obs(self):
        q, qd, tip, b = self.sim.q(), self.sim.qd(), self.sim.tip_world(), self.block()
        vb = self.sim.data.qvel[self.block_v:self.block_v + 3]
        yaw = [math.cos(q[3]), math.sin(q[3])]
        if self.obs_mode == "relative":
            parts = [yaw, q[6:8], qd[CTRL], vb, b - tip, self.goal - b]
        else:
            parts = [q[:3], yaw, q[6:8], qd[CTRL], tip, self.goal, self.goal - tip, b, vb, b - tip, self.goal - b]
        return np.concatenate(parts).astype(np.float32)

    def _info(self):
        b, tip = self.block(), self.sim.tip_world()
        return {"d_goal": float(np.linalg.norm((b - self.goal)[:2])), "d_tip": float(np.linalg.norm(b - tip))}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        r, s = self.np_random, self.sim
        s.reset()
        start = s.home.copy()                                   # random drone start
        start[:4] = [r.uniform(-0.1, 0.1), r.uniform(-0.1, 0.1), r.uniform(0.45, 0.60), r.uniform(-0.2, 0.2)]
        for adr, v in zip(s.qadr, start):
            s.data.qpos[adr] = v
        s.target, self.nominal, self.drift = start.copy(), start.copy(), np.zeros(3)
        s.data.ctrl[:8] = start
        b = np.array([r.uniform(0.30, 0.55), r.uniform(-0.20, 0.20), 0.02])     # random block
        ang, dist = r.uniform(-math.pi / 4, math.pi / 4), r.uniform(0.12, 0.25)  # random target
        self.goal = b + np.array([dist * math.cos(ang), dist * math.sin(ang), 0.0])
        s.data.qpos[self.block_q:self.block_q + 7] = [*b, 1, 0, 0, 0]
        s.data.qvel[self.block_v:self.block_v + 6] = 0
        s.model.geom_pos[self.target_geom] = (self.goal[0], self.goal[1], 0.0008)
        s.model.site_pos[self.goal_site] = (0, 0, -1)
        mujoco.mj_forward(s.model, s.data)
        self.steps = 0
        return self._obs(), self._info()

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        q6 = self.sim.q()[CTRL]
        tgt6 = self.nominal[CTRL] + a * ACT_VEL * DT              # velocity command -> new position target
        tgt6 = np.clip(tgt6, q6 - MAX_LEAD, q6 + MAX_LEAD)
        tgt6 = np.clip(tgt6, ENV_LIMITS[:, 0], ENV_LIMITS[:, 1])
        tgt = self.nominal.copy()
        tgt[CTRL], tgt[4:6] = tgt6, 0.0                           # pitch and roll held level
        self.nominal = tgt.copy()
        if self.hover_drift > 0:                                  # Ornstein-Uhlenbeck drift, tau = 0.5 s
            tau = 0.5
            self.drift += -self.drift * DT / tau + self.hover_drift * math.sqrt(2 * DT / tau) * self.np_random.normal(size=3)
            tgt = tgt.copy()
            tgt[:3] += self.drift
        self.sim.step_targets(tgt)
        self.steps += 1
        info = self._info()
        success = info["d_goal"] < 0.04
        reward = -(info["d_goal"] + 0.5 * info["d_tip"]) - 0.01 * float(np.sum(a ** 2)) + (10.0 if success else 0.0)
        info["is_success"] = success
        return self._obs(), reward, success, self.steps >= self.max_steps, info

    def render(self, width=480, height=360):
        if self.renderer is None:
            self.renderer, self.cam = mujoco.Renderer(self.sim.model, height, width), mujoco.MjvCamera()
            self.cam.azimuth, self.cam.elevation, self.cam.distance = 135, -25, 1.6
        self.cam.lookat[:] = 0.5 * (self.sim.data.xpos[self.sim.drone_id] + self.block())
        self.renderer.update_scene(self.sim.data, self.cam)
        return self.renderer.render()
""")

md(r"""
**Check.** This notebook's `PushEnv` is a short, push-only copy of `sim/envs.py` (which also supports other tasks we
dropped). The trained policies were trained on `sim/envs.py`, so we confirm both give the same states and rewards.
""")
code(r"""
from sim.envs import DroneArmEnv

max_diff = 0.0
for mode in ["full", "relative"]:
    for seed in range(3):
        a_env, b_env = PushEnv(mode, hover_drift=0.02), DroneArmEnv("push", "paddle", obs_mode=mode, hover_jitter=0.02)
        oa, _ = a_env.reset(seed=seed); ob, _ = b_env.reset(seed=seed)
        rng = np.random.default_rng(seed)
        for _ in range(100):
            act = rng.uniform(-1, 1, 6)
            oa, ra, *_ = a_env.step(act); ob, rb, *_ = b_env.step(act)
            max_diff = max(max_diff, np.abs(oa - ob).max(), abs(ra - rb))
print("largest difference in state or reward:", max_diff)
""")

code(r"""
env = PushEnv()
env.reset(seed=100_000)
plt.figure(figsize=(6, 4.5))
plt.imshow(env.render()); plt.axis("off")
plt.title("Start of test episode 100000: drone, arm with paddle, block, green target")
plt.show()
""")

md(r"""
## 3. Scripted baseline

The scripted controller reads the true block and target positions and works in **three phases**:

1. move the paddle above a point 6.5 cm behind the block, facing the target;
2. lower the paddle;
3. push along the block-to-target line, re-aiming every step. If the paddle slips off the line by more than 3 cm, start over at phase 1.

Each command is proportional control: $a = \text{clip}\big(K\,(x_{des} - x)/v_{max},\ -1,\ 1\big)$, with
$K$ = 4 1/s (position), 3 1/s (yaw) and 6 1/s (arm joints). The arm shape comes from inverse kinematics (`arm_ik`).
""")
code(r"""
K_POS, K_YAW, K_ARM = 4.0, 3.0, 6.0
wrap = lambda a: (a + math.pi) % (2 * math.pi) - math.pi


class ScriptedPush:
    def __init__(self, env):
        self.env, self.phase = env, 0

    def command(self, tip_des, yaw_des, arm=(0.09, 0.29)):
        q, tip = self.env.sim.q(), self.env.sim.tip_world()
        des = np.zeros(6)
        des[:3] = (tip_des - tip) * K_POS                          # drone moves the tip
        des[3] = wrap(yaw_des - q[3]) * K_YAW                      # face the push direction
        des[4:6] = (np.array(arm_ik(*arm)) - q[6:8]) * K_ARM       # hold a fixed arm shape
        return np.clip(des / ACT_VEL, -1, 1)

    def __call__(self, obs=None):
        e = self.env
        if e.steps == 0:
            self.phase = 0
        b, g, tip = e.block(), e.goal, e.sim.tip_world()
        u = (g - b)[:2] / max(np.linalg.norm((g - b)[:2]), 1e-6)  # unit push direction
        yaw, u3 = math.atan2(u[1], u[0]), np.array([u[0], u[1], 0.0])
        behind = b - u3 * 0.065
        if self.phase == 0:                                        # 1. above the start point
            p = behind + [0, 0, 0.08]
            if np.linalg.norm(tip - p) < 0.025 and abs(wrap(yaw - e.sim.q()[3])) < 0.1:
                self.phase = 1
            return self.command(p, yaw)
        if self.phase == 1:                                        # 2. lower behind the block
            p = behind + [0, 0, 0.005]
            if abs(tip[2] - p[2]) < 0.015:
                self.phase = 2
            return self.command(p, yaw)
        rel = (tip - b)[:2]                                        # 3. push
        if abs(rel[0] * u[1] - rel[1] * u[0]) > 0.03 or rel @ u > 0:
            self.phase = 0                                         # slipped off: start over
        p = b + u3 * (rel @ u + 0.03)
        p[2] = b[2] - 0.015
        return self.command(p, yaw)
""")

md(r"""
## 4. PPO training

PPO trains two neural networks (each 2 hidden layers of 256 tanh units): the **actor** picks the action, the **critic**
predicts the future reward. Each update: collect 8192 steps (8 episodes in parallel × 1024), score every action
against the critic's prediction (the advantage), then improve both networks with Adam, changing the action
probabilities by at most 20% (the clip). The inputs are normalized with a running mean and standard deviation.

Training checks the policy every 50k steps on 20 validation episodes and **stops early** once it succeeds in
at least 95% of them four times in a row. Below is the training code. It is switched off (`RETRAIN = False`), because
one run takes about 4-8 minutes and the six trained runs are already in `runs/`. The repository version
(`tools/train.py`) is the same, but runs the 8 environments in parallel processes and also records videos.
""")
code(r"""
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

PPO_SETTINGS = dict(n_steps=1024, batch_size=512, n_epochs=10, learning_rate=3e-4, gamma=0.99, gae_lambda=0.95,
                    clip_range=0.2, ent_coef=0.0, policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])))


class StopAt95(BaseCallback):
    # after each validation: stop when success >= 0.95 for 4 validations in a row
    def __init__(self):
        super().__init__(); self.hits = 0
    def _on_step(self):
        sr = np.mean(self.parent._is_success_buffer)
        self.hits = self.hits + 1 if sr >= 0.95 else 0
        return self.hits < 4


def train_ppo(obs_mode, seed, out_dir, max_steps=6_000_000):
    make = lambda rank: (lambda: Monitor(PushEnv(obs_mode), info_keywords=("is_success",)))
    venv = VecNormalize(DummyVecEnv([make(i) for i in range(8)]), norm_obs=True, norm_reward=True, clip_obs=10.0)
    val_env = VecNormalize(DummyVecEnv([make(0)]), norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
    model = PPO("MlpPolicy", venv, seed=seed, device="cpu", **PPO_SETTINGS)
    val = EvalCallback(val_env, n_eval_episodes=20, eval_freq=50_000 // 8, best_model_save_path=str(out_dir),
                       log_path=str(out_dir), callback_after_eval=StopAt95())
    model.learn(total_timesteps=max_steps, callback=val)
    venv.save(str(pathlib.Path(out_dir) / "vecnormalize.pkl"))
    return model


RETRAIN = False
if RETRAIN:
    train_ppo("relative", seed=0, out_dir=ROOT / "runs_notebook" / "relative_s0")
""")

md(r"""
**Validation curves of the six saved runs.** The relative state (19 entries) reaches the stopping rule sooner.
""")
code(r"""
RUNS = {f"PPO full s{k}": f"push_paddle_ppo_s{k}" for k in range(3)}
RUNS.update({f"PPO relative s{k}": f"push_paddle_ppo_rel_s{k}" for k in range(3)})

plt.figure(figsize=(7, 3.8))
for label, run in RUNS.items():
    ev = np.load(ROOT / "runs" / run / "evaluations.npz")
    plt.plot(ev["timesteps"] / 1e6, ev["successes"].mean(axis=1), "-" if "full" in label else "--",
             color="tab:blue" if "full" in label else "tab:orange", label=label, alpha=0.8)
plt.xlabel("training steps (millions)"); plt.ylabel("validation success rate (-)")
plt.title("Validation success during training (20 episodes per check)")
plt.legend(ncol=2, fontsize=8); plt.grid(alpha=0.3); plt.show()
""")

md(r"""
## 5. Test results on 100 unseen episodes

All agents get the same 100 test layouts (seeds 100000-100099), never used in training or validation. We record
success, the final block-to-target distance, and the time to finish (successful episodes only).
""")
code(r"""
def load_ppo(run):
    # trained network + the normalization statistics it was trained with
    summary = json.loads((ROOT / "runs" / run / "summary.json").read_text())
    mode = summary["env_kw"].get("obs_mode", "full")
    model = PPO.load(ROOT / "runs" / run / "best_model.zip", device="cpu")
    norm = VecNormalize.load(str(ROOT / "runs" / run / "vecnormalize.pkl"), DummyVecEnv([lambda: PushEnv(mode)]))
    norm.training = False
    return (lambda env: (lambda obs: model.predict(norm.normalize_obs(obs), deterministic=True)[0])), mode


AGENTS = {"Scripted": ((lambda env: ScriptedPush(env)), "full")}
AGENTS.update({label: load_ppo(run) for label, run in RUNS.items()})


def run_episodes(make_policy, obs_mode, seeds, hover_drift=0.0):
    env = PushEnv(obs_mode, hover_drift)
    policy = make_policy(env)
    out = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(policy(obs))
            done = term or trunc
        out.append((info["is_success"], info["d_goal"] * 100, env.steps * DT))
    return np.array(out, dtype=float)       # columns: success, final distance (cm), time (s)


t0 = time.time()
TEST = {name: run_episodes(pol, mode, range(100_000, 100_100)) for name, (pol, mode) in AGENTS.items()}
print(f"evaluated {len(TEST)} agents in {time.time() - t0:.0f} s")
""")
code(r"""
rows = ["| Agent | Test success | Final distance (cm) | Time to finish (s) |", "|---|---|---|---|"]
for name, res in TEST.items():
    ok = res[:, 0] == 1
    rows.append(f"| {name} | {res[:, 0].mean():.2f} | {res[:, 1].mean():.2f} | {res[ok, 2].mean():.2f} |")
display(Markdown("\n".join(rows)))
""")

md(r"""
With a still drone, PPO succeeds in about 97% of the test episodes against 100% for the script, but finishes the push
about three times faster: it moves to the block and pushes in one motion, while the script works through its three phases.
""")

md(r"""
## 6. Robustness to hover drift

A real drone never hovers perfectly still (the Voliro T's specified interaction accuracy is ±2 cm). We add the slow random
drift from Part 2 to the drone's position target, with a long-run standard deviation of 0, 2 and 4 cm, and test every
agent on the same 50 episodes (seeds 300000-300049).

Running all of it takes over half an hour (failed episodes run the full 300 steps), so by default we load the saved
results of `tools/robustness.py` and `tools/obs_ablation.py`. Set `RECOMPUTE = True` to rerun it here with `run_episodes`.
""")
code(r"""
import csv

DRIFTS_CM = [0, 1, 2, 4]
RECOMPUTE = False
if RECOMPUTE:
    DRIFT = {name: [run_episodes(pol, mode, range(300_000, 300_050), d / 100)[:, 0].mean() for d in DRIFTS_CM]
             for name, (pol, mode) in AGENTS.items()}
else:
    ppo = {r["run"]: r for r in csv.DictReader(open(ROOT / "results" / "obs_ablation.csv"))}
    scr = {r["agent"]: r for r in csv.DictReader(open(ROOT / "results" / "robustness_push.csv"))}["scripted_paddle"]
    DRIFT = {"Scripted": [float(scr["nominal"])] + [float(scr[f"jitter {d} cm"]) for d in DRIFTS_CM[1:]]}
    DRIFT.update({label: [float(ppo[run][f"drift {d} cm"]) for d in DRIFTS_CM] for label, run in RUNS.items()})

rows = ["| Agent | " + " | ".join(f"drift {d} cm" for d in DRIFTS_CM) + " |", "|---" * (len(DRIFTS_CM) + 1) + "|"]
rows += [f"| {name} | " + " | ".join(f"{v:.2f}" for v in vals) + " |" for name, vals in DRIFT.items()]
display(Markdown("\n".join(rows)))
""")
code(r"""

groups = {"Scripted": ["Scripted"], "PPO full (34)": [k for k in DRIFT if "full" in k],
          "PPO relative (19)": [k for k in DRIFT if "relative" in k]}
x = np.arange(len(DRIFTS_CM))
plt.figure(figsize=(7, 3.8))
for i, (g, members) in enumerate(groups.items()):
    vals = np.array([DRIFT[m] for m in members])
    plt.bar(x + (i - 1) * 0.27, vals.mean(axis=0), 0.27, label=g,
            yerr=[vals.mean(0) - vals.min(0), vals.max(0) - vals.mean(0)] if len(members) > 1 else None, capsize=3)
plt.xticks(x, [f"{d} cm" for d in DRIFTS_CM]); plt.xlabel("hover drift (standard deviation)")
plt.ylabel("success rate (-)"); plt.ylim(0, 1.05)
plt.title("Push success under hover drift (50 episodes; bars: min-max over 3 PPO seeds)")
plt.legend(loc="upper right"); plt.grid(axis="y", alpha=0.3); plt.show()
""")

md(r"""
At 4 cm drift the scripted controller succeeds only about a quarter of the time. Its fixed thresholds (for example,
"start lowering only when the paddle is within 2.5 cm of the start point") keep failing as the drone wanders, so it
restarts over and over. The PPO policies react to the new state every 20 ms and succeed more than half the time.
""")

md(r"""
## 7. Video: scripted (left) vs PPO relative state (right) at 4 cm drift

The same four episodes for both (seeds 300000-300003), recorded by `tools/record_drift_videos.py`.
""")
code(r"""
Video(str(ROOT / "videos" / "push_drift4cm_scripted_vs_ppo.mp4"), embed=True, width=720)
""")

md(r"""
## Where everything is

| File | Contents |
|---|---|
| `sim/drone_arm.py` | MuJoCo model of the drone and arm, kinematics (`arm_ik`) |
| `sim/envs.py` | Full environment (the notebook's `PushEnv` is its push-only version) |
| `sim/scripted.py` | Scripted controller (the notebook's `ScriptedPush`) |
| `tools/train.py` | PPO training with validation, early stopping and the 100-episode test |
| `tools/robustness.py`, `tools/obs_ablation.py` | Full robustness and state-comparison studies |
| `runs/` | The six trained policies |
| `results/`, `figures/`, `videos/` | Result tables, report figures and videos |
""")

nb = nbf.v4.new_notebook(cells=cells)
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
if "--no-run" not in sys.argv:
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
nbf.write(nb, OUT)
print("wrote", OUT)
