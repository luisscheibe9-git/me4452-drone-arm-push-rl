"""Smoke test: tiny 2-link arm + block in MuJoCo. Benchmarks speed, saves a video, optionally opens the viewer.

Run from the project folder:  .venv\\Scripts\\python.exe tools\\smoke_test.py [--viewer]
"""
import argparse
import pathlib
import time

import imageio.v2 as imageio
import mujoco
import mujoco.viewer
import numpy as np
import torch
from winutil import raise_window

XML = """
<mujoco model="smoke_arm">
  <option timestep="0.005" gravity="0 0 -9.81"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <worldbody>
    <light pos="0 -1 2" dir="0 0.5 -1"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.8 0.8 0.8 1"/>
    <body name="base" pos="0 0 0.6">
      <geom type="cylinder" size="0.04 0.04" rgba="0.3 0.3 0.3 1"/>
      <body name="link1">
        <joint name="j1" type="hinge" axis="0 1 0" range="-170 170" damping="0.2"/>
        <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.02" mass="0.3" rgba="0.2 0.4 0.9 1"/>
        <body name="link2" pos="0.3 0 0">
          <joint name="j2" type="hinge" axis="0 1 0" range="-150 150" damping="0.2"/>
          <geom type="capsule" fromto="0 0 0 0.3 0 0" size="0.018" mass="0.2" rgba="0.9 0.4 0.2 1"/>
          <site name="ee" pos="0.3 0 0" size="0.02" rgba="1 0 0 1"/>
        </body>
      </body>
    </body>
    <body name="block" pos="0.35 0 0.025">
      <freejoint/>
      <geom type="box" size="0.025 0.025 0.025" mass="0.1" rgba="0.1 0.7 0.2 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="m1" joint="j1" gear="1" ctrlrange="-3 3"/>
    <motor name="m2" joint="j2" gear="1" ctrlrange="-3 3"/>
  </actuator>
</mujoco>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viewer", action="store_true", help="open the interactive viewer for ~10 s")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    (root / "videos").mkdir(exist_ok=True)

    model = mujoco.MjModel.from_xml_string(XML)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)

    n = 100_000
    t0 = time.perf_counter()
    for _ in range(n):
        data.ctrl[:] = rng.uniform(-1, 1, 2)
        mujoco.mj_step(model, data)
    dt = time.perf_counter() - t0
    print(f"sim speed: {n / dt:,.0f} steps/s ({n / dt * model.opt.timestep:.0f}x real time)")

    mujoco.mj_resetData(model, data)
    frames = []
    with mujoco.Renderer(model, 480, 640) as renderer:
        for i in range(450):
            if i % 30 == 0:
                data.ctrl[:] = rng.uniform(-2, 2, 2)
            mujoco.mj_step(model, data)
            if i % 6 == 0:
                renderer.update_scene(data)
                frames.append(renderer.render())
    out = root / "videos" / "smoke_test.mp4"
    imageio.mimwrite(out, frames, fps=30)
    print(f"video saved: {out} ({len(frames)} frames)")
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}")

    if args.viewer:
        mujoco.mj_resetData(model, data)
        with mujoco.viewer.launch_passive(model, data) as v:
            t_end = time.time() + 20
            raised = False
            while v.is_running() and time.time() < t_end:
                if not raised:
                    raised = raise_window("MuJoCo")
                data.ctrl[:] = rng.uniform(-1, 1, 2)
                mujoco.mj_step(model, data)
                v.sync()
                time.sleep(model.opt.timestep)
            closed_by_user = not v.is_running()
        print("viewer closed by user" if closed_by_user else "viewer closed after 20 s timeout")


if __name__ == "__main__":
    main()
