r"""Robustness test: success rate of trained policies vs. the scripted baseline under conditions never seen
in training (hover jitter, heavier block, different friction, sensor noise).

  .venv\Scripts\python.exe tools\robustness.py --task push [--n 50] [--seeds 0]
Uses every finished run of that task with the given seed(s), plus the scripted baseline for each end effector.
Writes results/robustness_<task>.csv, .md and robustness_<task>_jitter.png (success vs hover jitter).
"""
import argparse
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
from play_policy import load_policy  # noqa: E402
from sim.envs import DroneArmEnv  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402

CONDITIONS = {
    "nominal": {},
    "jitter 1 cm": {"hover_jitter": 0.01},
    "jitter 2 cm": {"hover_jitter": 0.02},
    "jitter 4 cm": {"hover_jitter": 0.04},
    "block 0.15 kg": {"block_mass": 0.15},
    "block 0.30 kg": {"block_mass": 0.30},
    "friction 0.3": {"block_friction": 0.3},
    "friction 1.2": {"block_friction": 1.2},
    "obs noise 5 mm": {"obs_noise": 0.005},
    "obs noise 1 cm": {"obs_noise": 0.01},
}
JITTER = ["nominal", "jitter 1 cm", "jitter 2 cm", "jitter 4 cm"]


def success_rate(make_pol, task, ee, kw, cond, n):
    env = DroneArmEnv(task=task, ee=ee, **kw, **cond)
    pol = make_pol(env)
    ok = 0
    for k in range(n):
        obs, info = env.reset(seed=300_000 + k)
        done = False
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            done = term or trunc
        ok += info["is_success"]
    return ok / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="push")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seeds", nargs="*", default=["0"])
    ap.add_argument("--plot-only", action="store_true", help="only rebuild the table/plot from the csv")
    ap.add_argument("--only", default="all", choices=["all", "ppo", "sac", "scripted"],
                    help="evaluate one group only -> robustness_<task>_<group>.csv (run groups in parallel, then --merge)")
    ap.add_argument("--merge", action="store_true", help="combine robustness_<task>_<group>.csv files, then report")
    a = ap.parse_args()
    out = ROOT / "results"
    if a.merge:
        parts = [out / f"robustness_{a.task}_{g}.csv" for g in ("ppo", "sac", "scripted")]
        lines = [p.read_text().strip().splitlines() for p in parts if p.exists()]
        (out / f"robustness_{a.task}.csv").write_text("\n".join([lines[0][0]] + [l for ls in lines for l in ls[1:]]) + "\n")
    if a.plot_only or a.merge:
        write_report(a.task, a.n)
        return
    runs = sorted(p for p in (ROOT / "runs").glob(f"{a.task}_*")
                  if (p / "summary.json").exists() and p.name.split("_s")[-1] in a.seeds)
    agents = []
    for r in runs:
        if a.only in ("all", r.name.split("_")[2]):
            pol, task, ee, kw = load_policy(r)
            agents.append((r.name, ee, kw, lambda env, pol=pol: pol))
    if a.only in ("all", "scripted"):
        for ee in sorted({r.name.split("_")[1] for r in runs}):
            agents.append((f"scripted_{ee}", ee, {}, lambda env: ScriptedPolicy(env)))
    table = {}
    for name, ee, kw, mk in agents:
        table[name] = {c: success_rate(mk, a.task, ee, kw, cfg, a.n) for c, cfg in CONDITIONS.items()}
        print(name, " ".join(f"{v:.2f}" for v in table[name].values()), flush=True)
    out.mkdir(exist_ok=True)
    cols = list(CONDITIONS)
    rows = [n + "," + ",".join(f"{t[c]:.2f}" for c in cols) for n, t in table.items()]
    suffix = "" if a.only == "all" else f"_{a.only}"
    (out / f"robustness_{a.task}{suffix}.csv").write_text("\n".join(["agent," + ",".join(cols)] + rows) + "\n")
    if a.only == "all":
        write_report(a.task, a.n)


def write_report(task, n=None):
    """Markdown table + grouped plot from results/robustness_<task>.csv (also usable alone: --plot-only)."""
    out = ROOT / "results"
    lines = (out / f"robustness_{task}.csv").read_text().strip().splitlines()
    cols = lines[0].split(",")[1:]
    table = {l.split(",")[0]: dict(zip(cols, map(float, l.split(",")[1:]))) for l in lines[1:]}
    md = [f"Success rate over {n or 50} episodes (seeds 300000+), task {task}. Scripted agents read the true state, "
          "so observation noise does not affect them (n/a).", "",
          "| agent | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for name, t in table.items():
        cells = ["n/a" if name.startswith("scripted") and c.startswith("obs noise") else f"{t[c]:.2f}" for c in cols]
        md.append(f"| {name} | " + " | ".join(cells) + " |")
    # group by method (ppo / sac / scripted) and end effector, mean over seeds
    groups = {}
    for name, t in table.items():
        parts = name.split("_")
        key = ("scripted", parts[1]) if parts[0] == "scripted" else (parts[2], parts[1])
        groups.setdefault(key, []).append(t)
    md += ["", "Mean over seeds (n = number of seeds):", "",
           "| method | ee | n | " + " | ".join(cols) + " |", "|---|---|---|" + "---|" * len(cols)]
    for (m, ee), ts in sorted(groups.items()):
        cells = ["n/a" if m == "scripted" and c.startswith("obs noise") else f"{np.mean([t[c] for t in ts]):.2f}"
                 for c in cols]
        md.append(f"| {m} | {ee} | {len(ts)} | " + " | ".join(cells) + " |")
    (out / f"robustness_{task}.md").write_text("\n".join(md) + "\n")
    colors = {"ppo": "#1f77b4", "sac": "#d62728", "scripted": "#555555"}
    styles = {"paddle": "-", "hook": "--", "gripper": ":"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = [0, 1, 2, 4]
    for (m, ee), ts in sorted(groups.items()):
        ax.plot(xs, [np.mean([t[c] for t in ts]) for c in JITTER], marker="o", color=colors[m], ls=styles.get(ee, "-"),
                label=f"{m.upper() if m != 'scripted' else 'scripted'} / {ee} (n={len(ts)})")
    ax.set_xlabel("drone hover jitter, std (cm)")
    ax.set_ylabel("success rate (-)")
    ax.set_ylim(-0.03, 1.03)
    ax.set_title(f"{task}: robustness to drone hover error (mean over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(out / f"robustness_{task}_jitter.png", dpi=130)


if __name__ == "__main__":
    main()
