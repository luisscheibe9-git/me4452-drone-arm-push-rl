r"""Figure 1 of Update 2: block diagram of the simulation and learning loop (push + paddle, PPO).

    .venv\Scripts\python.exe tools\update2_block_diagram.py   -> figures/block_diagram.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "figures" / "block_diagram.png"
fig, ax = plt.subplots(figsize=(10, 4.6))
ax.set_xlim(0, 100), ax.set_ylim(0, 46), ax.axis("off")


def box(x, y, w, h, title, lines, fc):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.6", fc=fc, ec="#444", lw=0.8))
    ax.text(x + w / 2, y + h - 2.2, title, ha="center", va="top", fontsize=11, weight="bold")
    ax.text(x + w / 2, y + h - 6.2, "\n".join(lines), ha="center", va="top", fontsize=8.6, linespacing=1.35)


def arrow(p, q, text=None, tx=None, ty=None, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=14, lw=1.2, color="#333",
                                 connectionstyle=f"arc3,rad={rad}"))
    if text:
        ax.text(tx, ty, text, ha="center", va="center", fontsize=8.6, color="#222")


box(2, 14, 27, 26, "Policy (actor)", ["neural network π_θ", "19 inputs → 2 × 256 tanh", "→ mean of 6 actions",
                                      "+ Gaussian noise (training)"], "#e8e6fb")
box(37, 14, 27, 26, "Environment", ["MuJoCo physics, 50 Hz", "Voliro T + 2-link arm", "paddle, block, target",
                                   "random layout each episode", "(+ drift / noise in tests)"], "#e0f3ec")
box(72, 14, 26, 26, "PPO update", ["critic V_φ(s): 2 × 256 tanh", "advantage Â_t (GAE)", "clipped loss, Adam",
                                  "every 8192 steps", "updates θ and φ"], "#fbeee1")
arrow((29.6, 33), (36.4, 33), "action a_t", 33, 36.2)
arrow((36.4, 21), (29.6, 21), "state s_t+1", 33, 18.0)
arrow((64.6, 27), (71.4, 27), "s, a, r", 68, 30.2)
ax.add_patch(FancyArrowPatch((85, 13.4), (15.5, 13.4), arrowstyle="-|>", mutation_scale=14, lw=1.2,
                             color="#a0522d", connectionstyle="arc3,rad=-0.25"))
ax.text(50, 2.2, "new weights θ (training only; frozen for validation and test)", ha="center", fontsize=8.6,
        color="#a0522d")
ax.text(50, 44.5, "reward r_t = − block-to-target − 0.5 · tip-to-block − 0.01 · |a|² + 10 on success",
        ha="center", fontsize=8.6, color="#222")
fig.tight_layout()
fig.savefig(OUT, dpi=140)
print("wrote", OUT)
