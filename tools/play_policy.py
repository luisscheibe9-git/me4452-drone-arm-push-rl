"""Watch a trained policy (or the scripted baseline) in the live viewer, or record it to video.

  .venv\\Scripts\\python.exe tools\\play_policy.py --run runs\\push_paddle_sac_s0            # live viewer, loops
  .venv\\Scripts\\python.exe tools\\play_policy.py --run runs\\push_paddle_sac_s0 --video videos\\push_sac.mp4 --episodes 4
  .venv\\Scripts\\python.exe tools\\play_policy.py --scripted --task push --ee hook --episodes 20   # numbers only + viewer
  add --no-viewer to skip the window, --final to use final_model instead of best_model.
"""
import argparse
import json
import pathlib
import sys
import time

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from sim.drone_arm import DT  # noqa: E402
from sim.envs import DroneArmEnv  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402
from winutil import raise_window  # noqa: E402


def load_policy(run, final=False):
    from stable_baselines3 import PPO, SAC
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    s = json.loads((run / "summary.json").read_text()) if (run / "summary.json").exists() else None
    algo = s["algo"] if s else ("ppo" if "_ppo_" in run.name else "sac")
    task = s["task"] if s else run.name.split("_")[0]
    ee = s["ee"] if s else run.name.split("_")[1]
    env_kw = s.get("env_kw", {}) if s else {}
    cls = PPO if algo == "ppo" else SAC
    model = cls.load(run / ("final_model.zip" if final else "best_model.zip"), device="cpu")
    vn = None
    vpath = run / ("vecnormalize_final.pkl" if final else "vecnormalize.pkl")
    if algo == "ppo" and vpath.exists():
        vn = VecNormalize.load(str(vpath), DummyVecEnv([lambda: DroneArmEnv(task=task, ee=ee, **env_kw)]))
        vn.training = False

    def pol(obs):
        o = vn.normalize_obs(obs) if vn is not None else obs
        return model.predict(o, deterministic=True)[0]
    return pol, task, ee, env_kw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=pathlib.Path)
    ap.add_argument("--scripted", action="store_true")
    ap.add_argument("--task", default="push")
    ap.add_argument("--ee", default="paddle")
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--seed", type=int, default=200_000)
    ap.add_argument("--video", type=pathlib.Path)
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--final", action="store_true")
    args = ap.parse_args()

    if args.scripted:
        task, ee, env_kw = args.task, args.ee, {}
        env = DroneArmEnv(task=task, ee=ee)
        pol = ScriptedPolicy(env)
    else:
        pol, task, ee, env_kw = load_policy(args.run, args.final)
        env = DroneArmEnv(task=task, ee=ee, **env_kw)

    # numbers
    succ, dist = [], []
    frames = []
    for k in range(args.episodes):
        obs, info = env.reset(seed=args.seed + k)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            done = term or trunc
            if args.video and env.steps % 2 == 0:
                frames.append(env.render(960, 544))
        if args.video:
            frames += [frames[-1]] * 10
        succ.append(info["is_success"])
        dist.append(info["d_goal"])
    print(f"{task} / {ee} / {'scripted' if args.scripted else args.run.name}: success {np.mean(succ):.2f} "
          f"over {args.episodes} episodes, mean final distance {np.mean(dist) * 100:.1f} cm")
    if args.video:
        args.video.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(args.video, frames, fps=25)
        print("saved", args.video)
    if args.no_viewer:
        return

    # live viewer: loop episodes until the window is closed
    with mujoco.viewer.launch_passive(env.sim.model, env.sim.data) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 135, -25, 2.2
        v.cam.lookat[:] = (0.4, 0.0, 0.25)
        raised, k = False, 0
        obs, _ = env.reset(seed=args.seed)
        while v.is_running():
            t0 = time.time()
            if not raised:
                raised = raise_window("MuJoCo")
            obs, r, term, trunc, info = env.step(pol(obs))
            if term or trunc:
                for _ in range(25):           # pause on the result
                    v.sync()
                    time.sleep(DT)
                k += 1
                obs, _ = env.reset(seed=args.seed + k)
            v.sync()
            time.sleep(max(0.0, DT - (time.time() - t0)))


if __name__ == "__main__":
    main()
