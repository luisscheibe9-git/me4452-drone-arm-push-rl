r"""Measure the scripted baseline on the same 100 test seeds used for trained policies (100000-100099).

  .venv\Scripts\python.exe tools\eval_scripted.py
Writes results/scripted_baseline.json  {"push/paddle": {"success": .., "dist_cm": ..}, ...}
"""
import json
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from sim.envs import TASKS, DroneArmEnv  # noqa: E402
from sim.drone_arm import END_EFFECTORS  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402

out = {}
for task in TASKS:
    for ee in END_EFFECTORS:
        if task == "pick" and ee != "gripper":
            continue
        env = DroneArmEnv(task=task, ee=ee)
        pol = ScriptedPolicy(env)
        s, d = [], []
        for k in range(100):
            obs, info = env.reset(seed=100_000 + k)
            done = False
            while not done:
                obs, r, term, trunc, info = env.step(pol(obs))
                done = term or trunc
            s.append(info["is_success"])
            d.append(info["d_goal"])
        out[f"{task}/{ee}"] = {"success": float(np.mean(s)), "dist_cm": float(np.mean(d) * 100)}
        print(task, ee, out[f"{task}/{ee}"])
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "scripted_baseline.json").write_text(json.dumps(out, indent=1))
