# Learning Aerial Manipulation: block pushing with a drone-mounted arm (ME 4452)

ME 4452 (Machine Learning in Mechanical Engineering, Cal Poly) project code for Luis Scheibe, Eric Decasper and
Anthony Angone. This repo contains the code and data for the report.

> **Note:** this is a new repository. We copied only the files relevant to this report here from our working
> repository, which also contains many unrelated experiments (other tasks, end effectors and algorithms).

A MuJoCo simulation of a Voliro T drone carrying our 2-link arm (link lengths 14.3 cm and 24.5 cm) with a paddle.
The task: push a 4 cm block to within 4 cm of a target in 6 s. We compare a PPO policy (Stable-Baselines3) with a
scripted proportional controller, with a still drone and under simulated hover drift. We also compare a full
34-entry state with a relative-only 19-entry state.

## Files

**Start here:** `ME4452_Push_Paddle_RL.ipynb` walks through the main code (environment, scripted controller, PPO training, test and drift results) in one notebook, with its outputs saved. Rebuild it with `tools\build_notebook.py`.

| Path | What it is |
|---|---|
| `sim/drone_arm.py` | MuJoCo model of the drone and arm, built in code (no CAD files), forward/inverse kinematics |
| `sim/envs.py` | Gymnasium environment: observation (`obs_mode="full"` 34 entries or `"relative"` 19), 6 velocity actions, reward, randomized episodes, drift/noise options |
| `sim/scripted.py` | Scripted baseline: proportional control plus inverse kinematics, three phases (align, lower, push) |
| `tools/train.py` | PPO training with validation every 50k steps, early stopping and test on seeds 100000-100099 |
| `tools/run_queue.py` | Runs the training jobs in `queues/*.txt` one after another |
| `tools/eval_scripted.py` | Scripted controller on the 100 test episodes -> `results/scripted_baseline.json` |
| `tools/robustness.py` | Drift, sensor noise and mass tests on seeds 300000-300049 -> `results/robustness_push.*` |
| `tools/scripted_drift_check.py` | Why the scripted controller fails under 4 cm drift -> `results/scripted_drift_check.json` |
| `tools/obs_ablation.py` | Full vs relative state comparison -> `results/obs_ablation.*` |
| `tools/update2_data.py` | Report numbers and figures -> `figures/` |
| `tools/update2_block_diagram.py` | Figure 1 block diagram -> `figures/block_diagram.png` |
| `tools/play_policy.py` | Watch or record a trained policy or the scripted controller |
| `tools/view_drone_arm.py`, `tools/smoke_test.py` | Interactive viewer and install check |
| `runs/push_paddle_ppo_s{0,1,2}` | Trained PPO policies, full state (best model, normalization stats, summary, validation curve, video) |
| `runs/push_paddle_ppo_rel_s{0,1,2}` | Trained PPO policies, relative state |
| `results/`, `figures/`, `videos/` | Result tables, report figures, example videos |
| `videos/push_drift4cm_scripted_vs_ppo.mp4` | Scripted (left) vs PPO relative state (right), same 4 episodes at 4 cm hover drift (seeds 300000-300003; 300001 is Figure 8). Made by `tools/record_drift_videos.py` |
| `videos/push_nodrift_scripted_vs_ppo.mp4` | Same comparison with a still drone (test seeds 100000-100003) |

## Setup

Python 3.11-3.13. Everything runs on a laptop CPU.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt      # Windows
.venv\Scripts\python.exe tools\smoke_test.py                     # install check
.venv\Scripts\python.exe tools\view_drone_arm.py                 # live viewer
```

## Reproduce

The trained policies are included, so the evaluations run without retraining:

```
.venv\Scripts\python.exe tools\play_policy.py --run runs\push_paddle_ppo_rel_s0 --episodes 3   # watch a policy
.venv\Scripts\python.exe tools\eval_scripted.py
.venv\Scripts\python.exe tools\robustness.py --task push --seeds 0 1 2
.venv\Scripts\python.exe tools\scripted_drift_check.py
.venv\Scripts\python.exe tools\obs_ablation.py
.venv\Scripts\python.exe tools\update2_data.py
```

To retrain (about 8 minutes per run on a laptop CPU; this overwrites `runs/`):

```
.venv\Scripts\python.exe tools\run_queue.py queues\ppo_push_paddle.txt    # full state, seeds 0-2
.venv\Scripts\python.exe tools\run_queue.py queues\obs_ablation.txt       # relative state, seeds 0-2
```

## Main results

| | Scripted | PPO full state (34) | PPO relative state (19) |
|---|---|---|---|
| Test success, 100 episodes | 1.00 | 0.97 | 0.97 |
| Training steps to early stop | - | 1.12 M | 0.82 M |
| Success at 4 cm hover drift | 0.24 | 0.57 | 0.61 |

Details: `results/obs_ablation.md`, `results/robustness_push.md`.
