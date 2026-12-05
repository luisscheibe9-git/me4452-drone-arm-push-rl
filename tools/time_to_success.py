r"""Time to complete the push: scripted vs the six PPO policies on the 100 test episodes (seeds 100000-100099).

    .venv\Scripts\python.exe tools\time_to_success.py      # -> results/time_to_success.json
Time = steps until success x 0.02 s, over successful episodes only.
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from play_policy import load_policy  # noqa: E402
from sim.envs import DroneArmEnv  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402

SEEDS = [100_000 + k for k in range(100)]


def run(make_pol, kw):
    env = DroneArmEnv(task="push", ee="paddle", **kw)
    pol = make_pol(env)
    t = {}
    for s in SEEDS:
        obs, info = env.reset(seed=s)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            done = term or trunc
        t[s] = env.steps * 0.02 if info["is_success"] else None
    return t


out = {"scripted": run(lambda env: ScriptedPolicy(env), {})}
for name in [f"push_paddle_ppo_s{k}" for k in range(3)] + [f"push_paddle_ppo_rel_s{k}" for k in range(3)]:
    pol, _, _, kw = load_policy(ROOT / "runs" / name)
    out[name] = run(lambda env, pol=pol: pol, kw)
summary = {}
for name, t in out.items():
    v = [x for x in t.values() if x is not None]
    both = [(t[s], out["scripted"][s]) for s in SEEDS if t[s] is not None and out["scripted"][s] is not None]
    summary[name] = dict(n_success=len(v), mean_s=float(np.mean(v)), median_s=float(np.median(v)),
                         mean_s_on_common=float(np.mean([a for a, _ in both])),
                         scripted_mean_s_on_common=float(np.mean([b for _, b in both])),
                         faster_than_scripted=int(sum(a < b for a, b in both)), n_common=len(both))
    print(name, summary[name], flush=True)
(ROOT / "results" / "time_to_success.json").write_text(json.dumps(summary, indent=1))
