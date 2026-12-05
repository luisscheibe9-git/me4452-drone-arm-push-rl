"""3D MuJoCo model: a Voliro T drone base (x, y, z, yaw, pitch, roll) carrying a 2-link arm.

Goal: explore what a 2-link arm of this type and size, mounted on a movable drone, can do (block tasks, RL).
It is NOT a hardware replica. From the senior-project firmware we only keep the arm type (2 links, parallel
hinge axes) and rough sizes (L1 ~ 14.3 cm, L2 ~ 24.5 cm). Everything else is a placeholder.

Drone: Voliro T (the project's platform), from the official spec sheet v3.2 (notes/refs/Voliro-T-Spec-sheet-v3.2.pdf):
omnidirectional tilt-rotor tri-copter, 3.7 kg + 1.3 kg batteries, max payload 1.0 kg, max takeoff 6.0 kg,
118 x 109 x 34 cm assembled, pitch +-90 deg. Layout (white teardrop body, two side booms with tilting
coaxial rotors, tilting tail rotor on a boom, curved front bumpers) is estimated from the spec-sheet photo.
The drone is still flown as a fully actuated rigid body (position actuators on 6 DoF), which is what its
thrust vectoring gives. The rotor nacelles tilt to point along the force the base actuators apply (visual only).

Frames: world z up. Drone body frame: x forward, y left, z up. The arm swings in the drone's x-z plane
(joint axes along body y); a positive joint angle swings the arm DOWN.
Interface: position targets for the 8 joints [x, y, z, yaw, pitch, roll, q1, q2]; `step_velocity` integrates
velocity commands into those targets (like the real servos' velocity mode, but holding position under load).
"""
import math

import mujoco
import numpy as np

# ---- arm: type and rough size from the firmware (m) ----
L1, L2 = 0.143, 0.245
# ---- placeholders (change freely) ----
ARM_MASS = (0.08, 0.10)              # kg (arm + mounts + paddle ~0.3 kg, under the 1.0 kg payload limit)
DRONE_MASS = 5.0                     # kg, Voliro T: 3.7 kg + 1.3 kg battery pair
SHOULDER = (0.12, 0.0, -0.07)        # arm mount point in the drone frame (m), under the nose
ARM_TORQUE_LIMIT = 1.5               # N*m per arm joint
# ---- Voliro T layout (m, body frame), estimated from the spec-sheet photo ----
SIDE_ROTOR_Y = 0.385                 # side rotor hubs at (0, +-0.385, 0)
SIDE_PROP_R = 0.17                   # coaxial pair per side
TAIL_ROTOR_X = -0.68                 # tail rotor hub at (-0.68, 0, 0)
TAIL_PROP_R = 0.08

JOINTS = ["dx", "dy", "dz", "dyaw", "dpitch", "droll", "q1", "q2"]
TILTS = ["tilt_l", "tilt_r", "tilt_t"]   # visual rotor tilt joints (driven automatically)
LIMITS = np.array([
    (-1.5, 1.5), (-1.5, 1.5), (0.12, 1.2),                      # x, y, z (m)
    (-math.pi, math.pi), (-math.pi / 2, math.pi / 2), (-0.6, 0.6),  # yaw, pitch (+-90 deg, spec), roll (rad)
    (math.radians(-100), math.radians(170)),                    # q1 shoulder
    (math.radians(-150), math.radians(150)),                    # q2 elbow
])
MAX_VEL = np.array([1.0, 1.0, 0.8, 1.5, 1.0, 1.0, 3.6, 3.6])   # m/s or rad/s command limits
DT = 0.02                            # control period (s)
SUBSTEPS = 10                        # physics steps per control period (0.002 s each)
SCENE_BLOCKS = ((0.35, 0.0), (0.30, 0.14), (0.42, -0.14))
SCENE_TARGET = (0.62, 0.0)


def arm_ik(dx, dz_down, elbow_up=True):
    """Tip offset from the shoulder (forward dx, downward dz_down, m) -> (q1, q2) in rad, or None."""
    c2 = (dx * dx + dz_down * dz_down - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    if abs(c2) > 1.0:
        return None
    q2 = math.acos(c2) * (1 if elbow_up else -1)
    q1 = math.atan2(dz_down, dx) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return q1, q2


def arm_fk(q1, q2):
    """(forward, downward) tip offset from the shoulder in the drone frame (m)."""
    return (L1 * math.cos(q1) + L2 * math.cos(q1 + q2), L1 * math.sin(q1) + L2 * math.sin(q1 + q2))


WHITE, CARBON, DARK, ORANGE = "0.93 0.93 0.92 1", "0.07 0.07 0.08 1", "0.14 0.14 0.15 1", "0.95 0.42 0.1 1"
NOCOL = 'contype="0" conaffinity="0"'


def _prop(r, z, ang, mass=0.0):
    """One 2-blade prop (blades + orange tips) in the rotor frame, at height z."""
    c, s = math.cos(ang), math.sin(ang)
    tip = 0.9 * r
    return (f'<geom type="box" pos="0 0 {z}" euler="0 0 {ang:.3f}" size="{r:.3f} {0.1 * r:.4f} 0.003" '
            f'mass="{mass}" rgba="{CARBON}" {NOCOL}/>'
            + "".join(f'<geom type="box" pos="{k * tip * c:.4f} {k * tip * s:.4f} {z}" euler="0 0 {ang:.3f}" '
                      f'size="{0.1 * r:.4f} {0.105 * r:.4f} 0.0035" mass="0" rgba="{ORANGE}" {NOCOL}/>'
                      for k in (-1, 1))
            )


def _voliro_xml():
    """Geoms and rotor bodies of the Voliro T, as children of the drone body. Total mass = DRONE_MASS."""
    parts, m = [], 0.0

    def g(xml, mass):
        nonlocal m
        m += mass
        parts.append(xml.replace("MASS", f"{mass:.3f}"))

    # side booms (carbon tubes) and tail boom
    for sgn in (1, -1):
        g(f'<geom type="capsule" fromto="0 {0.09 * sgn} 0 0 {(SIDE_ROTOR_Y - 0.03) * sgn:.3f} 0" size="0.011" '
          f'mass="MASS" rgba="{CARBON}" {NOCOL}/>', 0.08)
    g(f'<geom type="capsule" fromto="-0.20 0 -0.01 {TAIL_ROTOR_X + 0.02} 0 -0.01" size="0.012" mass="MASS" '
      f'rgba="{CARBON}" {NOCOL}/>', 0.12)
    # front bumpers: curved carbon-lattice arcs (polyline through points read off the photo)
    arc = [(0.06, 0.13, 0.0), (0.18, 0.20, 0.03), (0.27, 0.27, 0.05), (0.28, 0.42, 0.05), (0.24, 0.55, 0.04)]
    for sgn in (1, -1):
        for (x0, y0, z0), (x1, y1, z1) in zip(arc, arc[1:]):
            g(f'<geom type="capsule" fromto="{x0} {y0 * sgn} {z0} {x1} {y1 * sgn} {z1}" size="0.011" '
              f'mass="MASS" rgba="{CARBON}" {NOCOL}/>', 0.025)
    # inspector/pilot camera pod at the front-top, joint hub at the rear
    g(f'<geom type="box" pos="0.08 0 0.045" size="0.03 0.075 0.03" mass="MASS" rgba="{DARK}" {NOCOL}/>', 0.15)
    g(f'<geom type="cylinder" pos="-0.215 0 -0.01" euler="0 1.5708 0" size="0.025 0.03" mass="MASS" '
      f'rgba="{DARK}" {NOCOL}/>', 0.05)
    # rotor nacelles: side pair tilts about the boom (body y), tail tilts about the tail boom (body x)
    rotors = []
    for name, sgn in (("tilt_l", 1), ("tilt_r", -1)):
        rotors.append(
            f'<body name="{name}" pos="0 {SIDE_ROTOR_Y * sgn} 0" gravcomp="1">'
            f'<joint name="{name}" type="hinge" axis="0 1 0" range="-3.1416 3.1416" armature="0.002" damping="0.05"/>'
            f'<geom type="cylinder" size="0.028 0.045" mass="0.32" rgba="{DARK}" {NOCOL}/>'
            f'<geom type="cylinder" pos="0 0 0.05" size="0.018 0.008" mass="0.02" rgba="0.75 0.75 0.78 1" {NOCOL}/>'
            f'<geom type="cylinder" pos="0 0 -0.05" size="0.018 0.008" mass="0.02" rgba="0.75 0.75 0.78 1" {NOCOL}/>'
            + _prop(SIDE_PROP_R, 0.058, 0.5 * sgn, 0.02) + _prop(SIDE_PROP_R, -0.058, -0.6 * sgn, 0.02)
            + '</body>')
        m += 0.40
    rotors.append(
        f'<body name="tilt_t" pos="{TAIL_ROTOR_X} 0 -0.01" gravcomp="1">'
        f'<joint name="tilt_t" type="hinge" axis="1 0 0" range="-1.5708 1.5708" armature="0.001" damping="0.02"/>'
        f'<geom type="cylinder" size="0.02 0.03" mass="0.17" rgba="{DARK}" {NOCOL}/>'
        + _prop(TAIL_PROP_R, 0.038, 0.3, 0.01) + '</body>')
    m += 0.18
    # white teardrop shell (wide at the front, tapering to the tail boom) takes the remaining mass
    rest = DRONE_MASS - m
    parts.insert(0, f'<geom name="shell" type="ellipsoid" pos="-0.01 0 0" size="0.10 0.125 0.065" '
                    f'mass="{0.75 * rest:.3f}" rgba="{WHITE}" {NOCOL}/>'
                    f'<geom type="ellipsoid" pos="-0.12 0 -0.005" size="0.11 0.07 0.05" '
                    f'mass="{0.25 * rest:.3f}" rgba="{WHITE}" {NOCOL}/>'
                    # dark vent slots on the top of the shell
                    + "".join(f'<geom type="box" pos="{x} {y} 0.058" size="0.022 0.004 0.006" mass="0" '
                              f'rgba="{CARBON}" {NOCOL}/>' for x in (0.0, -0.05) for y in (0.05, -0.05)))
    return "\n      ".join(parts + rotors)


END_EFFECTORS = ("paddle", "hook", "gripper")   # block-task tools; "pen" (wall drawing) is extra
# ---- arm mount orientation ----
#   down: hinge axes along drone y, the arm swings in the forward/down plane (floor tasks; the default)
#   face: hinge axes along drone x, the arm swings in the left-right/down plane, parallel to a wall in front
#         (the mount turned 90 deg). Link 0 angle hangs straight down; +q1 swings toward drone +y (left).
MOUNTS = ("down", "face")
FACE_SHOULDER = (0.25, 0.0, -0.03)   # face mount point (m, drone frame), at the nose ahead of the bumpers
PEN_LEN, PEN_TRAVEL = 0.07, 0.015    # marker sticks out of the arm plane (m); spring travel (m)
PEN_K, PEN_PRELOAD = 150.0, 0.005    # spring (N/m) and preload compression (m): 0.75 N at first touch
GRIP_OPEN = 0.035                    # gripper finger travel (m per finger, from closed)


def _ee_xml(ee):
    """End effector at the end of link 2 (link frame: x along the link, y = drone left/right,
    z = 'forward face' when the arm hangs straight down). Each defines the 'tip' site at its working point."""
    red = "0.9 0.1 0.1 1"
    if ee == "paddle":   # flat plate, face normal along link z: pushes things forward
        return (f'<geom name="ee" type="box" pos="{L2 - 0.015} 0 0" size="0.03 0.04 0.004" mass="0.02" rgba="{red}"/>'
                f'<site name="tip" pos="{L2 + 0.015} 0 0" size="0.006" rgba="1 1 0 1"/>')
    if ee == "hook":     # rod extension + finger pointing back toward the drone (-z): reach past a block and pull
        return (f'<geom name="ee" type="capsule" fromto="{L2} 0 0 {L2 + 0.03} 0 0" size="0.007" mass="0.01" rgba="{red}"/>'
                f'<geom name="ee2" type="capsule" fromto="{L2 + 0.03} 0 0.004 {L2 + 0.03} 0 -0.055" size="0.007" '
                f'mass="0.01" rgba="{red}"/>'
                f'<site name="tip" pos="{L2 + 0.03} 0 -0.03" size="0.006" rgba="1 1 0 1"/>')
    if ee == "gripper":  # palm + two fingers that slide along link y (drone left/right) and close on a block
        f = 'friction="1.5 0.01 0.001" condim="4" rgba="0.85 0.85 0.9 1"'
        return (f'<geom name="ee" type="box" pos="{L2 + 0.005} 0 0" size="0.006 0.05 0.015" mass="0.02" rgba="{red}"/>'
                + "".join(
                    f'<body name="finger_{s}" pos="{L2 + 0.011} {sg * 0.005} 0">'
                    f'<joint name="finger_{s}" type="slide" axis="0 {sg} 0" range="0 {GRIP_OPEN}" damping="0.5" '
                    f'armature="0.001"/>'
                    f'<geom type="box" pos="0.03 {sg * 0.004} 0" size="0.03 0.004 0.013" mass="0.01" {f}/></body>'
                    for s, sg in (("l", 1), ("r", -1)))
                + f'<site name="tip" pos="{L2 + 0.04} 0 0" size="0.006" rgba="1 1 0 1"/>')
    if ee == "pen":      # spring-loaded marker along link y (out of the arm plane); joint "pen" = compression (m)
        return (f'<geom name="ee" type="box" pos="{L2} 0.008 0" size="0.012 0.008 0.012" mass="0.01" rgba="{red}"/>'
                f'<body name="pen" pos="{L2} 0.016 0">'
                f'<joint name="pen" type="slide" axis="0 -1 0" range="0 {PEN_TRAVEL}" stiffness="{PEN_K}" '
                f'springref="{-PEN_PRELOAD}" damping="1.5" armature="0.002"/>'
                f'<geom name="pen_geom" type="capsule" fromto="0 0 0 0 {PEN_LEN} 0" size="0.006" mass="0.01" '
                f'friction="0.25 0.005 0.0001" rgba="0.1 0.2 0.85 1"/>'
                f'<site name="tip" pos="0 {PEN_LEN + 0.006} 0" size="0.004" rgba="1 1 0 1"/></body>')
    raise ValueError(f"unknown end effector {ee!r}; choose from {END_EFFECTORS + ('pen',)}")


def build_xml(blocks=SCENE_BLOCKS, target=SCENE_TARGET, ee="paddle", mount="down", board_x=None):
    """mount: see MOUNTS. board_x: if given, a vertical whiteboard whose front face is the plane x = board_x."""
    assert mount in MOUNTS, mount
    sx, sy, sz = SHOULDER if mount == "down" else FACE_SHOULDER
    frame = "" if mount == "down" else ' xyaxes="0 0 -1 1 0 0"'
    board = "" if board_x is None else (
        f'<geom name="board" type="box" pos="{board_x + 0.01} 0 0.55" size="0.01 0.9 0.45" rgba="0.98 0.98 0.97 1" '
        f'contype="1" conaffinity="3" friction="0.25 0.005 0.0001"/>'
        f'<geom type="box" pos="{board_x + 0.02} 0 0.55" size="0.008 0.93 0.48" rgba="0.6 0.62 0.65 1" '
        f'contype="0" conaffinity="0"/>')
    m1, m2 = ARM_MASS
    lim = LIMITS
    block_xml = "\n".join(
        f'''    <body name="block{i}" pos="{x} {y} 0.02">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02" mass="0.05" rgba="{c}" contype="1" conaffinity="3" friction="0.6 0.005 0.0001"/>
    </body>''' for i, ((x, y), c) in enumerate(zip(blocks, ("0.9 0.25 0.2 1", "0.2 0.6 0.9 1", "0.95 0.8 0.2 1"))))
    act = []
    gains = {"dx": (3000, 300, 200), "dy": (3000, 300, 200), "dz": (3000, 300, 250),
             "dyaw": (400, 40, 60), "dpitch": (400, 40, 60), "droll": (400, 40, 60),
             "q1": (30, 1.0, ARM_TORQUE_LIMIT), "q2": (30, 1.0, ARM_TORQUE_LIMIT)}
    for name, (lo, hi) in zip(JOINTS, lim):
        kp, kv, f = gains[name]
        act.append(f'<position name="a_{name}" joint="{name}" kp="{kp}" kv="{kv}" '
                   f'ctrlrange="{lo:.5f} {hi:.5f}" forcerange="-{f} {f}"/>')
    for name in TILTS:
        act.append(f'<position name="a_{name}" joint="{name}" kp="20" kv="0.6" ctrlrange="-3.1416 3.1416" '
                   f'forcerange="-5 5"/>')
    if ee == "gripper":  # ctrl = opening per finger (m); both fingers follow the same command
        for s in ("l", "r"):
            act.append(f'<position name="a_finger_{s}" joint="finger_{s}" kp="200" kv="5" '
                       f'ctrlrange="0 {GRIP_OPEN}" forcerange="-8 8"/>')
    return f"""
<mujoco model="drone_arm">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <global offwidth="1280" offheight="720"/><quality shadowsize="4096"/>
    <headlight ambient="0.45 0.45 0.45" diffuse="0.35 0.35 0.35" specular="0.05 0.05 0.05"/>
  </visual>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.55 0.7 0.9" rgb2="0.95 0.97 1" width="512" height="512"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.88 0.9" rgb2="0.76 0.79 0.83" width="300" height="300"/>
    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.08"/>
  </asset>
  <default><geom contype="2" conaffinity="0" friction="0.8 0.005 0.0001"/></default>
  <worldbody>
    <light pos="0.5 -0.8 2.0" dir="-0.2 0.4 -1" diffuse="0.55 0.55 0.55"/>
    <camera name="iso" mode="targetbody" target="drone" pos="1.8 -1.8 1.25"/>
    <camera name="side" pos="0.15 -2.3 0.55" xyaxes="1 0 0 0 0.2 1"/>
    <camera name="top" pos="0.15 0 2.9" xyaxes="0 -1 0 1 0 0"/>
    <geom name="floor" type="plane" size="1.5 1.5 0.1" material="grid" contype="1" conaffinity="3"/>
    <geom name="target" type="cylinder" pos="{target[0]} {target[1]} 0.0008" size="0.05 0.0006"
          rgba="0.2 0.8 0.3 0.7" contype="0" conaffinity="0"/>
    <site name="goal" pos="0 0 -1" type="sphere" size="0.025" rgba="0.1 0.9 0.2 0.6"/>
{block_xml}
    {board}
    <body name="drone" pos="0 0 0" gravcomp="1">
      <joint name="dx" type="slide" axis="1 0 0" armature="0.5"/>
      <joint name="dy" type="slide" axis="0 1 0" armature="0.5"/>
      <joint name="dz" type="slide" axis="0 0 1" armature="0.5"/>
      <joint name="dyaw" type="hinge" axis="0 0 1" armature="0.02"/>
      <joint name="dpitch" type="hinge" axis="0 1 0" armature="0.02"/>
      <joint name="droll" type="hinge" axis="1 0 0" armature="0.02"/>
      {_voliro_xml()}
      <body name="shoulder" pos="{sx} {sy} {sz}"{frame}>
        <geom type="box" pos="-0.02 0 0.02" size="0.04 0.025 0.012" mass="0.03" rgba="{DARK}" contype="0" conaffinity="0"/>
        <geom type="box" size="0.025 0.03 0.025" mass="0.05" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>
        <body name="link1">
          <joint name="q1" type="hinge" axis="0 1 0" damping="0.01" armature="0.002"/>
          <geom type="capsule" fromto="0 0 0 {L1} 0 0" size="0.013" mass="{m1}" rgba="0.2 0.4 0.9 1"/>
          <body name="link2" pos="{L1} 0 0">
            <joint name="q2" type="hinge" axis="0 1 0" damping="0.01" armature="0.002"/>
            <geom type="box" size="0.022 0.03 0.022" mass="0.05" rgba="0.15 0.15 0.15 1" contype="0" conaffinity="0"/>
            <geom type="capsule" fromto="0 0 0 {L2} 0 0" size="0.011" mass="{m2}" rgba="0.95 0.55 0.15 1"/>
            {_ee_xml(ee)}
          </body>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    {chr(10).join("    " + a for a in act).strip()}
  </actuator>
</mujoco>
"""


class DroneArmSim:
    def __init__(self, **xml_kw):
        self.model = mujoco.MjModel.from_xml_string(build_xml(**xml_kw))
        self.data = mujoco.MjData(self.model)
        self.qadr = [self.model.joint(n).qposadr[0] for n in JOINTS]
        self.dadr = [self.model.joint(n).dofadr[0] for n in JOINTS]
        self.ee = xml_kw.get("ee", "paddle")
        self.tip_id = self.model.site("tip").id
        self.drone_id = self.model.body("drone").id
        self.dof_xyz = [self.model.joint(n).dofadr[0] for n in ("dx", "dy", "dz")]
        self.dof_yaw = self.model.joint("dyaw").dofadr[0]
        # weight carried by gravity compensation (drone body + nacelles), i.e. what the rotors lift at hover
        self.hover_weight = 9.81 * DRONE_MASS
        self.home = self._home_targets()
        self.target = self.home.copy()
        self.reset()

    @staticmethod
    def _home_targets():
        q1, q2 = arm_ik(0.18, 0.26)
        return np.array([0.0, 0.0, 0.50, 0.0, 0.0, 0.0, q1, q2])

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        self.target = self.home.copy()
        for adr, v in zip(self.qadr, self.target):
            self.data.qpos[adr] = v
        self.data.ctrl[:8] = self.target
        self.data.ctrl[8:11] = 0.0
        self.grip = 0.0                       # gripper opening command (m per finger), gripper only
        self.data.ctrl[11:] = 0.0
        self.tilt = np.zeros(3)
        mujoco.mj_forward(self.model, self.data)

    def q(self):
        return np.array([self.data.qpos[a] for a in self.qadr])

    def qd(self):
        return np.array([self.data.qvel[a] for a in self.dadr])

    def tip_world(self):
        return self.data.site_xpos[self.tip_id].copy()

    def block_pos(self, i=0):
        return self.data.xpos[self.model.body(f"block{i}").id].copy()

    def step_targets(self, targets, n=SUBSTEPS):
        self.target = np.clip(np.asarray(targets, float), LIMITS[:, 0], LIMITS[:, 1])
        self.data.ctrl[:8] = self.target
        self.data.ctrl[8:11] = self._rotor_tilts()
        self.data.ctrl[11:] = self.grip
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def _rotor_tilts(self):
        """Visual only: tilt the nacelles so thrust points along (weight support + base actuator force),
        expressed in the body frame; differential side tilt makes the yaw torque. Low-pass filtered."""
        f = self.data.qfrc_actuator[self.dof_xyz] + np.array([0.0, 0.0, self.hover_weight])
        fb = self.data.xmat[self.drone_id].reshape(3, 3).T @ f
        side = math.atan2(fb[0], fb[2])
        tail = math.atan2(-fb[1], fb[2])
        yaw_tau = self.data.qfrc_actuator[self.dof_yaw]
        d = float(np.clip(yaw_tau / (SIDE_ROTOR_Y * max(np.linalg.norm(fb), 1.0)), -0.5, 0.5))
        want = np.array([side - d, side + d, float(np.clip(tail, -1.4, 1.4))])
        self.tilt += 0.3 * (want - self.tilt)
        return self.tilt

    def step_velocity(self, cmd):
        """cmd: 8 velocities in [-1, 1] x MAX_VEL; integrated into the position targets."""
        v = np.clip(np.asarray(cmd, float), -1, 1) * MAX_VEL
        self.step_targets(self.target + v * DT)


# ---- scripted demo: fly up to a block, push it to the target, retreat, yaw, return ----
# (time s, x, y, z, yaw rad, pitch rad, tip forward m, tip down m); tip offsets are relative to the shoulder
DEMO = [
    (0.0, 0.00, 0.0, 0.50, 0.0, 0.0, 0.18, 0.26),
    (1.5, 0.00, 0.0, 0.50, 0.0, 0.0, 0.18, 0.26),
    (4.0, 0.10, 0.0, 0.38, 0.0, 0.0, 0.09, 0.29),   # approach: paddle just behind block 0
    (4.8, 0.10, 0.0, 0.38, 0.0, 0.0, 0.09, 0.29),
    (8.0, 0.38, 0.0, 0.38, 0.0, 0.0, 0.09, 0.29),   # push block 0 toward the target
    (9.0, 0.38, 0.0, 0.38, 0.0, 0.0, 0.09, 0.29),
    (11.0, 0.38, 0.0, 0.62, 0.0, 0.0, 0.18, 0.10),  # lift away
    (13.0, 0.38, 0.0, 0.62, 0.7, 0.0, 0.18, 0.10),  # yaw the whole drone (arm swings sideways)
    (15.0, 0.38, 0.0, 0.62, -0.4, 0.0, 0.18, 0.10),
    (16.5, 0.38, 0.0, 0.70, 0.0, 0.7, 0.18, 0.10),  # pitch nose-down (rotors tilt back to stay level)
    (18.0, 0.38, 0.0, 0.70, 0.0, -0.7, 0.18, 0.10), # pitch nose-up
    (20.0, 0.00, 0.0, 0.50, 0.0, 0.0, 0.18, 0.26),  # fly home
]


def demo_targets(t):
    times = [k[0] for k in DEMO]
    t = min(max(t, times[0]), times[-1])
    i = max(j for j in range(len(DEMO) - 1) if DEMO[j][0] <= t)
    t0, t1 = DEMO[i][0], DEMO[i + 1][0]
    s = (t - t0) / (t1 - t0)
    s = s * s * (3 - 2 * s)                       # smoothstep
    a, b = np.array(DEMO[i][1:]), np.array(DEMO[i + 1][1:])
    x, y, z, yaw, pitch, dx, dz = a + (b - a) * s
    q1, q2 = arm_ik(dx, dz)
    return np.array([x, y, z, yaw, pitch, 0.0, q1, q2])


DEMO_DURATION = DEMO[-1][0]
