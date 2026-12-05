"""Train PPO or SAC on a DroneArmEnv task (Stable-Baselines3, CPU).

  .venv\\Scripts\\python.exe tools\\train.py --task reach --ee paddle --algo sac --steps 300000
  .venv\\Scripts\\python.exe tools\\train.py --task push --ee hook --algo ppo --steps 3000000 --seed 1

Writes runs/<task>_<ee>_<algo>_s<seed>/:
  best_model.zip (+ vecnormalize.pkl for PPO), final_model.zip, evaluations.npz (success rate over time),
  videos/step_XXXXXXX.mp4 (one deterministic episode every --video-freq steps), summary.json.
TensorBoard logs: runs/tb  (tensorboard --logdir runs/tb).
"""
import argparse
import json
import pathlib
import sys
import time

import imageio.v2 as imageio
import numpy as np
import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sim.envs import DroneArmEnv  # noqa: E402


def make_env(task, ee, seed, rank, **kw):
    def _f():
        env = Monitor(DroneArmEnv(task=task, ee=ee, **kw), info_keywords=("is_success",))
        env.reset(seed=seed * 1000 + rank)
        return env
    return _f


def rollout(model, env, vecnorm=None, seed=0, render=False, deterministic=True):
    """One episode on a raw DroneArmEnv. Returns (success, final distance, frames)."""
    obs, info = env.reset(seed=seed)
    frames, done = [], False
    while not done:
        o = vecnorm.normalize_obs(obs) if vecnorm is not None else obs
        a, _ = model.predict(o, deterministic=deterministic)
        obs, r, term, trunc, info = env.step(a)
        done = term or trunc
        if render and env.steps % 2 == 0:
            frames.append(env.render())
    if render:
        for _ in range(12):  # hold the last frame a moment
            frames.append(frames[-1])
    return info["is_success"], info["d_goal"], frames


class VideoCallback(BaseCallback):
    def __init__(self, task, ee, out_dir, every, env_kw):
        super().__init__()
        self.env = DroneArmEnv(task=task, ee=ee, **env_kw)
        self.out, self.every, self.next = out_dir, every, 0

    def _on_step(self):
        if self.num_timesteps >= self.next:
            self.next += self.every
            self.out.mkdir(parents=True, exist_ok=True)
            vn = self.model.get_vec_normalize_env()
            ok, d, frames = rollout(self.model, self.env, vn, seed=12345, render=True)
            imageio.mimwrite(self.out / f"step_{self.num_timesteps:07d}.mp4", frames, fps=25)
            self.logger.record("video/success", float(ok))
        return True


class StopOnSuccess(BaseCallback):
    """Called after each evaluation: stop when eval success >= thresh for `patience` evaluations in a row."""
    def __init__(self, thresh, patience):
        super().__init__()
        self.thresh, self.patience, self.hits = thresh, patience, 0

    def _on_step(self):
        ev = self.parent
        sr = float(np.mean(ev._is_success_buffer)) if ev._is_success_buffer else 0.0
        self.hits = self.hits + 1 if sr >= self.thresh else 0
        return self.hits < self.patience


class SaveVecNormalize(BaseCallback):
    def __init__(self, path):
        super().__init__()
        self.path = path

    def _on_step(self):
        vn = self.model.get_vec_normalize_env()
        if vn is not None:
            vn.save(str(self.path))
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="reach")
    ap.add_argument("--ee", default="paddle")
    ap.add_argument("--algo", default="sac", choices=["ppo", "sac"])
    ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-envs", type=int, default=0, help="0 = algo default (PPO 8, SAC 4)")
    ap.add_argument("--eval-freq", type=int, default=20_000)
    ap.add_argument("--video-freq", type=int, default=0, help="0 = steps/6")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--device", default="cpu", help="cpu or cuda (cuda needs the .venv-gpu environment)")
    ap.add_argument("--name", default="")
    ap.add_argument("--push-reach-w", type=float, default=0.5)
    ap.add_argument("--obs-mode", default="full", choices=["full", "relative"],
                    help="observation ablation (see sim/envs.py); runs with 'relative' should get their own --name")
    ap.add_argument("--stop-success", type=float, default=0.95, help="stop early at this eval success rate...")
    ap.add_argument("--stop-patience", type=int, default=4, help="...held for this many evals in a row (0 = off)")
    ap.add_argument("--checkpoint-freq", type=int, default=0,
                    help="save the model every N env steps to <run>/checkpoints (for the learning-progress video)")
    ap.add_argument("--runs-dir", default="runs", help="parent folder of the run (e.g. runs_showcase)")
    ap.add_argument("--finalize-only", action="store_true",
                    help="no training: test the existing best_model of this run and write summary.json")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    name = args.name or f"{args.task}_{args.ee}_{args.algo}_s{args.seed}"
    run = ROOT / args.runs_dir / name
    run.mkdir(parents=True, exist_ok=True)
    env_kw = dict(push_reach_w=args.push_reach_w)
    if args.obs_mode != "full":
        env_kw["obs_mode"] = args.obs_mode
    n_envs = args.n_envs or (8 if args.algo == "ppo" else 4)
    if args.finalize_only:
        steps_done = int(np.load(run / "evaluations.npz")["timesteps"][-1])
        finalize(args, name, run, n_envs, env_kw, steps_done, float("nan"))
        return
    vec_cls = SubprocVecEnv if args.algo == "ppo" else DummyVecEnv   # SAC is update-bound: skip IPC overhead
    venv = vec_cls([make_env(args.task, args.ee, args.seed, i, **env_kw) for i in range(n_envs)])
    eval_env = DummyVecEnv([make_env(args.task, args.ee, args.seed + 777, 0, **env_kw)])
    if args.algo == "ppo":
        venv = VecNormalize(venv, norm_obs=True, norm_reward=True, clip_obs=10.0, gamma=0.99)
        eval_env = VecNormalize(eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
        model = PPO("MlpPolicy", venv, n_steps=1024, batch_size=512, n_epochs=10, learning_rate=3e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0,
                    policy_kwargs=dict(net_arch=dict(pi=[256, 256], vf=[256, 256])),
                    tensorboard_log=str(ROOT / "runs" / "tb"), seed=args.seed, verbose=0, device=args.device)
    else:
        model = SAC("MlpPolicy", venv, buffer_size=1_000_000, batch_size=256, learning_rate=3e-4,
                    gamma=0.98, tau=0.005, learning_starts=5000, train_freq=1, gradient_steps=2,
                    policy_kwargs=dict(net_arch=[256, 256]),
                    tensorboard_log=str(ROOT / "runs" / "tb"), seed=args.seed, verbose=0, device=args.device)
    save_vn = SaveVecNormalize(run / "vecnormalize.pkl")
    evalcb = EvalCallback(eval_env, n_eval_episodes=20, eval_freq=max(args.eval_freq // n_envs, 1),
                          best_model_save_path=str(run), log_path=str(run), deterministic=True,
                          callback_on_new_best=save_vn if args.algo == "ppo" else None, verbose=0,
                          callback_after_eval=StopOnSuccess(args.stop_success, args.stop_patience)
                          if args.stop_patience else None)
    video_every = args.video_freq or max(args.steps // 6, 1)
    cb_list = [evalcb, VideoCallback(args.task, args.ee, run / "videos", video_every, env_kw)]
    if args.checkpoint_freq:
        ck = run / "checkpoints"
        ck.mkdir(exist_ok=True)
        model.save(ck / "ckpt_0_steps")                      # the untrained policy, too
        if args.algo == "ppo":
            venv.save(str(ck / "ckpt_vecnormalize_0_steps.pkl"))
        cb_list.append(CheckpointCallback(max(args.checkpoint_freq // n_envs, 1), str(ck), name_prefix="ckpt",
                                          save_vecnormalize=args.algo == "ppo"))
    cbs = CallbackList(cb_list)
    t0 = time.time()
    model.learn(total_timesteps=args.steps, callback=cbs, tb_log_name=name, progress_bar=False)
    train_s = time.time() - t0
    model.save(run / "final_model")
    if args.algo == "ppo":
        venv.save(str(run / "vecnormalize_final.pkl"))
    venv.close()
    finalize(args, name, run, n_envs, env_kw, model.num_timesteps, train_s)


def finalize(args, name, run, n_envs, env_kw, steps_done, train_s):
    # final test: 100 episodes with the best checkpoint, seeds never seen in training/eval
    best_cls = PPO if args.algo == "ppo" else SAC
    best = best_cls.load(run / "best_model.zip", device="cpu")
    vn = None
    if args.algo == "ppo":
        vn = VecNormalize.load(str(run / "vecnormalize.pkl"), DummyVecEnv([make_env(args.task, args.ee, 0, 0, **env_kw)]))
        vn.training = False
    test_env = DroneArmEnv(task=args.task, ee=args.ee, **env_kw)
    res = [rollout(best, test_env, vn, seed=100_000 + k)[:2] for k in range(100)]
    ok, frames_ok, frames = rollout(best, test_env, vn, seed=100_000, render=True)
    imageio.mimwrite(run / "best_policy.mp4", frames, fps=25)
    ev = np.load(run / "evaluations.npz")
    summary = dict(name=name, task=args.task, ee=args.ee, algo=args.algo, seed=args.seed, steps=steps_done,
                   max_steps=args.steps,
                   n_envs=n_envs, train_minutes=round(train_s / 60, 1) if train_s == train_s else None,
                   test_success_rate=float(np.mean([r[0] for r in res])),
                   test_final_dist_cm=float(np.mean([r[1] for r in res]) * 100),
                   eval_timesteps=ev["timesteps"].tolist(),
                   eval_success=ev["successes"].mean(axis=1).tolist() if "successes" in ev else [],
                   env_kw=env_kw)
    (run / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if not k.startswith("eval_")}))


if __name__ == "__main__":
    main()
