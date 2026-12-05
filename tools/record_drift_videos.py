r"""Side-by-side videos: scripted controller (left) vs relative-state PPO (right) on the same episodes.

    .venv\Scripts\python.exe tools\record_drift_videos.py
Writes videos/push_drift4cm_scripted_vs_ppo.mp4 (4 cm hover drift, seeds 300000-300003, the robustness-test
episodes; seed 300001 is Figure 8 of Update 2) and videos/push_nodrift_scripted_vs_ppo.mp4 (still drone, test seeds
100000-100003).
"""
import pathlib
import sys

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from play_policy import load_policy  # noqa: E402
from sim.envs import DroneArmEnv  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402

W, H = 640, 368
try:
    FONT = ImageFont.truetype("arial.ttf", 20)
except OSError:
    FONT = ImageFont.load_default()


def run(make_pol, kw, cond, seed):
    env = DroneArmEnv(task="push", ee="paddle", **kw, **cond)
    pol = make_pol(env)
    obs, info = env.reset(seed=seed)
    frames, done = [env.render(W, H)], False
    while not done:
        obs, r, term, trunc, info = env.step(pol(obs))
        done = term or trunc
        if env.steps % 2 == 0:
            frames.append(env.render(W, H))
    return frames, bool(info["is_success"]), info["d_goal"] * 100


def label(img, text, ok):
    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, W, 30), fill=(0, 0, 0))
    d.text((8, 4), text, fill=(255, 255, 255), font=FONT)
    if ok is not None:
        d.text((W - 150, 4), "SUCCESS" if ok else "FAIL", fill=(80, 220, 80) if ok else (240, 80, 80), font=FONT)
    return np.asarray(im)


def make(name, cond, seeds, title):
    pol, _, _, kw = load_policy(ROOT / "runs" / "push_paddle_ppo_rel_s0")
    out = []
    for s in seeds:
        a, sa, da = run(lambda env: ScriptedPolicy(env), {}, cond, s)
        b, sb, db = run(lambda env: pol, kw, cond, s)
        n = max(len(a), len(b))
        for k in range(n + 20):  # hold the end 0.8 s
            la = label(a[min(k, len(a) - 1)], f"Scripted  {title}  seed {s}", sa if k >= len(a) - 1 else None)
            lb = label(b[min(k, len(b) - 1)], f"PPO (relative state)  {title}", sb if k >= len(b) - 1 else None)
            out.append(np.hstack([la, lb]))
        print(f"{name} seed {s}: scripted {'ok' if sa else 'fail'} {da:.1f} cm, PPO {'ok' if sb else 'fail'} "
              f"{db:.1f} cm", flush=True)
    p = ROOT / "videos" / name
    imageio.mimwrite(p, out, fps=25)
    print("saved", p)


if __name__ == "__main__":
    make("push_drift4cm_scripted_vs_ppo.mp4", {"hover_jitter": 0.04}, [300_000 + k for k in range(4)], "4 cm drift")
    make("push_nodrift_scripted_vs_ppo.mp4", {}, [100_000 + k for k in range(4)], "no drift")
