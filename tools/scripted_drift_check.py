r"""Why does the scripted push fail under hover drift? Counts how often it aborts the push and where failed episodes end.

    .venv\Scripts\python.exe tools\scripted_drift_check.py      # -> results/scripted_drift_check.json

Scripted push phases (sim/scripted.py): 0 = align above the pre-push point (needs tip within 2.5 cm and yaw within
0.1 rad), 1 = lower behind the block, 2 = push (aborts back to 0 if the tip is > 3 cm off the push line).
Uses the robustness seeds 300000+ and the paddle.
"""
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sim.envs import DroneArmEnv  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402

N = 30
out = {}
for jit in (0.0, 0.02, 0.04):
    env = DroneArmEnv(task="push", ee="paddle", hover_jitter=jit)
    pol = ScriptedPolicy(env)
    final, aborts, reached, succ = Counter(), [], 0, 0
    for k in range(N):
        obs, _ = env.reset(seed=300000 + k)
        done, prev, n_abort, saw_push = False, 0, 0, False
        while not done:
            a = pol(obs)
            n_abort += prev == 2 and pol.phase == 0
            saw_push |= pol.phase == 2
            prev = pol.phase
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        succ += info["is_success"]
        if not info["is_success"]:
            final[{0: "aligning", 1: "lowering", 2: "pushing"}[pol.phase]] += 1
        aborts.append(n_abort)
        reached += saw_push
    out[f"{jit * 100:.0f} cm"] = dict(episodes=N, successes=succ, reached_push_phase=reached,
                                      mean_push_aborts=round(sum(aborts) / N, 2), failed_by_final_phase=dict(final))
    print(jit, out[f"{jit * 100:.0f} cm"])
(ROOT / "results" / "scripted_drift_check.json").write_text(json.dumps(out, indent=1))
