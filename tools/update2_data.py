r"""Numbers and figures for Project Update 2 (push + paddle only; scripted vs PPO full state vs PPO relative state).

    .venv\Scripts\python.exe tools\update2_data.py
Needs runs/push_paddle_ppo_s0..2 and runs/push_paddle_ppo_rel_s0..2 (gitignored; see queues/ppo.txt and
queues/obs_ablation.txt) and results/obs_ablation.csv (tools/obs_ablation.py).
Writes figures/numbers.json and the figures in figures/.
"""
import csv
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
from sim.envs import DroneArmEnv  # noqa: E402
from sim.scripted import ScriptedPolicy  # noqa: E402

OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FULL = [f"push_paddle_ppo_s{k}" for k in range(3)]
REL = [f"push_paddle_ppo_rel_s{k}" for k in range(3)]
N = 50
EXTRA = {"block 0.15 kg": {"block_mass": 0.15}, "block 0.30 kg": {"block_mass": 0.30},
         "friction 0.3": {"block_friction": 0.3}, "friction 1.2": {"block_friction": 1.2}}


def episodes(make_pol, kw, cond, seeds, render_seed=None):
    """Run episodes; return per-episode (success, min tip-block distance, final block-goal distance) and frames."""
    env = DroneArmEnv(task="push", ee="paddle", **kw, **cond)
    pol = make_pol(env)
    res, frames = [], []
    for s in seeds:
        obs, info = env.reset(seed=s)
        done, dmin = False, info["d_tip"]
        while not done:
            obs, r, term, trunc, info = env.step(pol(obs))
            dmin = min(dmin, info["d_tip"])
            done = term or trunc
            if s == render_seed and env.steps % 15 == 0:
                frames.append(env.render())
        if s == render_seed:
            frames.append(env.render())
        res.append((bool(info["is_success"]), dmin, info["d_goal"]))
    return res, frames


def agents():
    out = [("scripted", {}, lambda env: ScriptedPolicy(env))]
    for name in FULL + REL:
        pol, task, ee, kw = load_policy(ROOT / "runs" / name)
        out.append((name, kw, lambda env, pol=pol: pol))
    return out


def main():
    nums = {"extra_conditions": {}, "failures_4cm": {}}
    seeds = [300_000 + k for k in range(N)]
    ags = agents()
    # heavier block / friction (scripted reads the true state; PPO with its own observation)
    for name, kw, mk in ags:
        nums["extra_conditions"][name] = {c: float(np.mean([r[0] for r in episodes(mk, kw, cfg, seeds)[0]]))
                                          for c, cfg in EXTRA.items()}
        print(name, nums["extra_conditions"][name], flush=True)
    # failure types at 4 cm drift: never reached the block (tip never within 4 cm) vs reached it but missed
    per = {}
    for name, kw, mk in ags:
        res, _ = episodes(mk, kw, {"hover_jitter": 0.04}, seeds)
        per[name] = res
        fails = [r for r in res if not r[0]]
        nums["failures_4cm"][name] = dict(success=sum(r[0] for r in res), failures=len(fails),
                                          never_reached_block=sum(r[1] > 0.04 for r in fails),
                                          reached_block_missed=sum(r[1] <= 0.04 for r in fails),
                                          mean_final_dist_cm_failed=float(np.mean([r[2] for r in fails]) * 100)
                                          if fails else None)
        print(name, nums["failures_4cm"][name], flush=True)
    # one 4 cm drift episode where the scripted controller fails and the relative-state PPO succeeds
    pick = next(s for s, a, b in zip(seeds, per["scripted"], per["push_paddle_ppo_rel_s0"]) if not a[0] and b[0])
    nums["strip_seed"] = pick
    rows = []
    for label, name in (("scripted", "scripted"), ("PPO (relative state)", "push_paddle_ppo_rel_s0")):
        kw, mk = next((k, m) for n, k, m in ags if n == name)
        res, fr = episodes(mk, kw, {"hover_jitter": 0.04}, [pick], render_seed=pick)
        idx = np.linspace(0, len(fr) - 1, 4).astype(int)
        rows.append((f"{label}: {'success' if res[0][0] else 'fail'}", [fr[i] for i in idx]))
    fig, ax = plt.subplots(2, 4, figsize=(10, 4.3))
    for r, (label, frs) in enumerate(rows):
        for c, img in enumerate(frs):
            ax[r][c].imshow(img)
            ax[r][c].set_xticks([]), ax[r][c].set_yticks([])
            if c == 0:
                ax[r][c].set_ylabel(label, fontsize=9)
            if r == 0:
                ax[r][c].set_title(["start", "1/3", "2/3", "end"][c], fontsize=9)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "drift_episode_strip.png", dpi=120)
    plt.close(fig)

    # drift plot: scripted vs PPO full vs PPO relative (values from results/robustness_push.csv and obs_ablation.csv)
    rob = {r["agent"]: r for r in csv.DictReader(open(ROOT / "results" / "robustness_push.csv"))}
    abl = {r["run"]: r for r in csv.DictReader(open(ROOT / "results" / "obs_ablation.csv"))}
    xs = [0, 1, 2, 4]
    scr = [float(rob["scripted_paddle"][c]) for c in ("nominal", "jitter 1 cm", "jitter 2 cm", "jitter 4 cm")]
    nums["drift"] = {"scripted": scr}
    fig, axp = plt.subplots(figsize=(6.5, 4))
    axp.plot(xs, scr, marker="s", color="black", label="scripted (1 controller)")
    for g, names, col in (("PPO full state (34)", FULL, "#1f77b4"), ("PPO relative state (19)", REL, "#d62728")):
        v = np.array([[float(abl[n][f"drift {x} cm"]) for x in xs] for n in names])
        nums["drift"][g] = v.mean(0).round(3).tolist()
        axp.plot(xs, v.mean(0), marker="o", color=col, label=f"{g}, mean of 3")
        axp.fill_between(xs, v.min(0), v.max(0), color=col, alpha=0.15)
    axp.set(xlabel="drone hover drift, standard deviation (cm)", ylabel="push success rate (-)", ylim=(-0.03, 1.03))
    axp.grid(alpha=0.3)
    axp.legend(loc="lower left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "drift_paddle.png", dpi=130)
    plt.close(fig)

    # push-only environment exploration (500 sampled layouts + starting distance)
    env = DroneArmEnv(task="push", ee="paddle")
    B, G, D = [], [], []
    for k in range(500):
        obs, info = env.reset(seed=k)
        B.append(env.block()[:2]), G.append(env.goal[:2]), D.append(info["d_goal"] * 100)
    B, G = np.array(B), np.array(G)
    fig, ax2 = plt.subplots(1, 2, figsize=(9, 3.8))
    ax2[0].scatter(B[:, 0], B[:, 1], s=6, c="tab:red", label="block start")
    ax2[0].scatter(G[:, 0], G[:, 1], s=6, c="tab:green", label="target")
    ax2[0].set(xlabel="x (m)", ylabel="y (m)", title="500 sampled push layouts", aspect="equal")
    ax2[0].legend(fontsize=8, loc="upper left")
    ax2[1].hist(D, bins=20, color="tab:gray")
    ax2[1].set(xlabel="initial block-to-target distance (cm)", ylabel="episodes", title="Starting distance")
    fig.tight_layout()
    fig.savefig(OUT / "push_layouts.png", dpi=120)
    plt.close(fig)
    nums["start_dist_cm"] = dict(mean=float(np.mean(D)), min=float(np.min(D)), max=float(np.max(D)))
    (OUT / "numbers.json").write_text(json.dumps(nums, indent=1))
    print(json.dumps(nums, indent=1))


if __name__ == "__main__":
    main()
