r"""Observation ablation for push + paddle + PPO: full 34-entry observation vs relative-only 19 entries.

Answers the instructor's 2026-11-30 comment that some states are redundant. Trains are done with
    .venv\Scripts\python.exe tools\run_queue.py queues\obs_ablation.txt     (runs/push_paddle_ppo_rel_s0..2)
and compared with the existing full-observation runs runs/push_paddle_ppo_s0..2 (same settings and seeds).
Then run
    .venv\Scripts\python.exe tools\obs_ablation.py
Writes results/obs_ablation.csv, results/obs_ablation.md, results/obs_ablation_curves.png and
results/obs_ablation_robustness.png. Test seeds: 100000-100099 (from each run's summary.json);
drift/noise seeds 300000-300049 (same episodes as tools/robustness.py).
"""
import json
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
from robustness import success_rate  # noqa: E402

GROUPS = {"full (34)": [f"push_paddle_ppo_s{k}" for k in range(3)],
          "relative (19)": [f"push_paddle_ppo_rel_s{k}" for k in range(3)]}
CONDS = {"drift 0 cm": {}, "drift 1 cm": {"hover_jitter": 0.01}, "drift 2 cm": {"hover_jitter": 0.02},
         "drift 4 cm": {"hover_jitter": 0.04}, "obs noise 5 mm": {"obs_noise": 0.005},
         "obs noise 1 cm": {"obs_noise": 0.01}}
N = 50


def main():
    rows, curves = [], {}
    for g, names in GROUPS.items():
        for name in names:
            run = ROOT / "runs" / name
            s = json.loads((run / "summary.json").read_text())
            pol, task, ee, kw = load_policy(run)
            r = dict(group=g, run=name, seed=s["seed"], steps_M=s["steps"] / 1e6, minutes=s["train_minutes"],
                     test_success=s["test_success_rate"], test_dist_cm=s["test_final_dist_cm"])
            for c, cfg in CONDS.items():
                r[c] = success_rate(lambda env: pol, task, ee, kw, cfg, N)
            rows.append(r)
            curves.setdefault(g, []).append((np.array(s["eval_timesteps"]), np.array(s["eval_success"])))
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)

    out = ROOT / "results"
    cols = list(rows[0])
    (out / "obs_ablation.csv").write_text("\n".join([",".join(cols)] + [",".join(
        f"{r[c]:.3f}" if isinstance(r[c], float) else str(r[c]) for c in cols) for r in rows]) + "\n")
    num = cols[3:]
    md = ["Push, paddle, PPO. Full observation (34 entries) vs relative-only (19 entries). Test: 100 episodes, "
          f"seeds 100000-100099. Drift and noise: {N} episodes, seeds 300000-300049.", "",
          "| group | run | " + " | ".join(num) + " |", "|---|---|" + "---|" * len(num)]
    for r in rows:
        md.append(f"| {r['group']} | {r['run']} | " + " | ".join(
            "n/a" if r[c] is None else (f"{r[c]:.2f}" if isinstance(r[c], float) else str(r[c])) for c in num) + " |")
    md += ["", "Mean over 3 seeds (min-max):", "", "| group | " + " | ".join(num) + " |", "|---|" + "---|" * len(num)]
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        cells = []
        for c in num:
            v = [r[c] for r in rs if r[c] is not None]
            cells.append(f"{np.mean(v):.2f} ({min(v):.2f}-{max(v):.2f})" if v else "n/a")
        md.append(f"| {g} | " + " | ".join(cells) + " |")
    (out / "obs_ablation.md").write_text("\n".join(md) + "\n")

    colors = {"full (34)": "#1f77b4", "relative (19)": "#d62728"}
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g, cs in curves.items():
        for k, (t, sr) in enumerate(cs):
            ax.plot(t / 1e6, sr, color=colors[g], alpha=0.8, lw=1.4, label=g if k == 0 else None)
    ax.set(xlabel="environment steps (millions)", ylabel="validation success rate (-)",
           title="Push, paddle, PPO: learning curves, 3 seeds each")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "obs_ablation_curves.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    xs = [0, 1, 2, 4]
    for g in GROUPS:
        rs = [r for r in rows if r["group"] == g]
        m = [np.mean([r[f"drift {x} cm"] for r in rs]) for x in xs]
        lo = [min(r[f"drift {x} cm"] for r in rs) for x in xs]
        hi = [max(r[f"drift {x} cm"] for r in rs) for x in xs]
        ax.plot(xs, m, marker="o", color=colors[g], label=f"{g}, mean of 3")
        ax.fill_between(xs, lo, hi, color=colors[g], alpha=0.15)
    ax.set(xlabel="drone hover drift, std (cm)", ylabel="success rate (-)",
           title=f"Push, paddle, PPO: success under drift ({N} episodes, band = min-max)")
    ax.set_ylim(-0.03, 1.03)
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(out / "obs_ablation_robustness.png", dpi=130)
    print("\n".join(md))


if __name__ == "__main__":
    main()
