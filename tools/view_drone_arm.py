"""Watch (and optionally record) the 3D drone + 2-link arm doing the scripted demo.

  .venv\\Scripts\\python.exe tools\\view_drone_arm.py                  # live viewer, loops until you close it
  .venv\\Scripts\\python.exe tools\\view_drone_arm.py --record --no-viewer --camera iso|side|top
  .venv\\Scripts\\python.exe tools\\view_drone_arm.py --check          # numbers only
"""
import argparse
import pathlib
import sys
import time

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from sim.drone_arm import DEMO_DURATION, DT, DroneArmSim, arm_fk, demo_targets  # noqa: E402
from winutil import raise_window  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--record", action="store_true")
ap.add_argument("--no-viewer", action="store_true")
ap.add_argument("--check", action="store_true")
ap.add_argument("--camera", choices=["iso", "side", "top"], default="iso")
args = ap.parse_args()
root = pathlib.Path(__file__).resolve().parent.parent
sim = DroneArmSim()
n_ticks = int(DEMO_DURATION / DT)

if args.check:
    sim.reset()
    errs, tip_errs = [], []
    for i in range(n_ticks):
        tgt = demo_targets(i * DT)
        sim.step_targets(tgt)
        errs.append(np.abs(sim.q() - tgt))
    e = np.max(errs, axis=0)
    print("max joint tracking error [x y z yaw pitch roll (m/rad), q1 q2 (rad)]:", np.round(e, 4))
    b = sim.block_pos(0)
    print(f"block 0 ended at x={b[0]:.3f} y={b[1]:.3f} (started 0.350, 0.000; target 0.62, 0.0)")
    sim.reset()
    q = sim.q()
    fk = arm_fk(q[6], q[7])
    th = q[6] + q[7]
    fk = (fk[0] + 0.015 * np.cos(th), fk[1] + 0.015 * np.sin(th))  # tip site sits 1.5 cm past the link end
    shoulder = sim.data.xpos[sim.model.body("shoulder").id]
    tip = sim.tip_world()
    print(f"tip vs analytic FK at home: forward {tip[0]-shoulder[0]:.4f} vs {fk[0]:.4f}, down {shoulder[2]-tip[2]:.4f} vs {fk[1]:.4f}")

if args.record:
    (root / "videos").mkdir(exist_ok=True)
    sim.reset()
    frames = []
    with mujoco.Renderer(sim.model, 720, 1280) as r:
        for i in range(n_ticks):
            sim.step_targets(demo_targets(i * DT))
            if i % 2 == 0:
                r.update_scene(sim.data, camera=args.camera)
                frames.append(r.render())
    out = root / "videos" / f"drone_arm_{args.camera}.mp4"
    imageio.mimwrite(out, frames, fps=25)
    print(f"saved {out} ({len(frames)} frames)")

if not args.no_viewer and not args.check:
    sim.reset()
    with mujoco.viewer.launch_passive(sim.model, sim.data) as v:
        v.cam.azimuth, v.cam.elevation, v.cam.distance = 125, -22, 2.6
        v.cam.lookat[:] = (0.15, 0.0, 0.3)
        raised, t_sim = False, 0.0
        while v.is_running():
            t0 = time.time()
            if not raised:
                raised = raise_window("MuJoCo")
            if t_sim >= DEMO_DURATION:
                sim.reset()
                t_sim = 0.0
            sim.step_targets(demo_targets(t_sim))
            t_sim += DT
            v.sync()
            time.sleep(max(0.0, DT - (time.time() - t0)))
    print("viewer closed")
