"""submission_v1: classical policy.

Components:
- instruction parser (regex over the engine's goal vocabulary)      -> policy/parse.py
- perception: right tripod camera at its nominal cell.json pose, colour segmentation
  (cyan fixture, light-grey parts) + back-projection onto known table-height planes
- planner: damped-least-squares IK on the simulator's own UR12e + 2F-140 MuJoCo model (vendored
  in policy/rcmodel), joint-space interpolation within the 0.05 rad/step limit
- skills: top-down pick with preshaped gripper, place in tray / drop over a hex pocket
The whole trajectory is planned at step 0 and streamed as 16-action chunks.
"""
from __future__ import annotations

import base64, math, os
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from rc_sdk.policy import Policy
from .parse import parse
from .rcmodel import cell, embodiment
from . import wristvision as wv

HOME_Q = np.array(embodiment.HOME_Q)
BASE_Z = cell.BASE_Z                      # world (table top z=0) = base frame + BASE_Z
FIX = __import__("json").loads((Path(__file__).parent / "rcmodel/assets/fixture_v3.json").read_text())
MM = 0.001
W, H = 640, 360
VMAX = 0.045
FLANGE_VMAX = 0.40        # m/s; the sim protective-stops above 0.6 m/s at tool0 (contestants/SAFETY.md)
CONTROL_DT = 0.05
# safety box on UR joint origins, base frame (SAFETY.md): (axis, bound, +1 lower / -1 upper), with margin
BOX = [(2, -0.18, 1), (1, 0.43, -1), (1, -0.58, 1), (0, -0.48, 1), (0, 0.93, -1)]
J1_RANGE = (HOME_Q[0] - math.radians(88.0), HOME_Q[0] + math.radians(88.0))
J3_RANGE = (math.radians(-158.0), math.radians(-32.0))
BOX_BODIES = ("shoulder_link", "upper_arm_link", "forearm_link", "wrist_1_link", "wrist_2_link", "wrist_3_link", "tool0")
# 2F-140: pad half-separation -> pad centre depth below gripperframe, and gripper command
PAD_Y = np.array([0.0036, 0.0092, 0.0249, 0.0402, 0.0545, 0.0675])
PAD_Z = np.array([0.1056, 0.1054, 0.1032, 0.0984, 0.0912, 0.0819])
PAD_G = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
FIX_BIAS = np.array([-0.021, 0.026])           # calibrated offset of the cyan-centroid fixture estimate


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def decode(b64: str) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(base64.b64decode(b64), np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Camera:
    def __init__(self, name: str):
        c = cell.CELL["cameras"][name]
        self.pos = np.array(c["pos"]) + [0, 0, BASE_Z]
        x = np.array(c["xyaxes"][:3]); y = np.array(c["xyaxes"][3:]); x /= np.linalg.norm(x)
        y -= x * (x @ y); y /= np.linalg.norm(y)
        self.R = np.column_stack([x, y, np.cross(x, y)])
        self.f = 0.5 * H / math.tan(math.radians(c["fovy"]) / 2)

    def rays(self, u, v):
        d = np.stack([(u - W / 2) / self.f, -(v - H / 2) / self.f, -np.ones_like(u, float)], -1)
        return d @ self.R.T

    def to_plane(self, u, v, z):
        d = self.rays(np.asarray(u, float), np.asarray(v, float))
        t = (z - self.pos[2]) / d[..., 2]
        return self.pos + t[..., None] * d


def fixture_pose(img: np.ndarray, cam: Camera):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 0] > 85) & (hsv[..., 0] < 105) & (hsv[..., 1] > 90)
    v, u = np.nonzero(m)
    nom = cell.FIXTURE_NOMINAL
    if len(u) < 200:
        return np.array(nom["xy"], float), math.radians(nom["yaw_deg"]), m
    p = cam.to_plane(u, v, 0.06)
    xy = np.median(p[:, :2], 0) + FIX_BIAS
    return xy, math.radians(nom["yaw_deg"]), m


def fixture_to_world(xy, yaw, local_mm):
    c, s = math.cos(yaw), math.sin(yaw)
    lx, ly = local_mm[0] * MM, local_mm[1] * MM
    return np.array([xy[0] + c * lx - s * ly, xy[1] + s * lx + c * ly])


def find_parts(img: np.ndarray, cam: Camera, cyan: np.ndarray):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] < 60) & (hsv[..., 2] > 150)
    m &= ~(cv2.dilate(cyan.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0)
    vv, uu = np.mgrid[0:H, 0:W]
    p = cam.to_plane(uu, vv, 0.012)
    m &= (p[..., 0] > 0.42) & (p[..., 0] < 1.0) & (p[..., 1] > -0.62) & (p[..., 1] < 0.0) & (vv > H * 0.25)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    parts = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < 25:
            continue
        pts = p[lab == i][:, :2]
        c = pts.mean(0); cov = np.cov((pts - c).T) + 1e-9 * np.eye(2)
        ev, evec = np.linalg.eigh(cov)
        length, width = 4 * math.sqrt(ev[1]), 4 * math.sqrt(ev[0])
        parts.append(dict(xy=c, axis=evec[:, 1], length=length, width=width, area=len(pts),
                          elong=length / max(width, 1e-3)))
    return parts


def pick_part(parts, kind, size=None):
    if not parts:
        return None
    if kind == "bolt":
        cand = [p for p in parts if p["elong"] > 1.6] or parts
    elif kind == "washer":
        cand = [p for p in parts if p["elong"] < 1.6 and p["length"] > 0.045] or parts
    else:  # nut
        cand = [p for p in parts if p["elong"] < 1.6] or parts
    key = (lambda p: p["length"]) if kind == "bolt" else (lambda p: p["area"])
    cand = sorted(cand, key=key)
    if size in ("smaller", "smallest", "shorter", "small"):
        return cand[0]
    return cand[-1]


def down_frame(d):
    z = np.array([0, 0, -1.0]); y = np.array([d[0], d[1], 0.0]); y /= np.linalg.norm(y)
    return np.column_stack([np.cross(y, z), y, z])


class Planner:
    def __init__(self):
        spec = embodiment.robot_spec()
        self.m = spec.compile(); self.d = mujoco.MjData(self.m)
        self.site = self.m.site(embodiment.GRIPPERFRAME).id
        self.box_ids = np.array([self.m.body(b).id for b in BOX_BODIES]); self.tool0 = self.m.body("tool0").id
        self.lo = np.array([-2 * math.pi] * 6); self.hi = -self.lo
        self.lo[2], self.hi[2] = -2.7925, 2.7925

    def safe(self, q) -> bool:
        if not (J1_RANGE[0] <= q[0] <= J1_RANGE[1] and J3_RANGE[0] <= q[2] <= J3_RANGE[1]):
            return False
        self.d.qpos[:6] = q; mujoco.mj_kinematics(self.m, self.d)
        pts = self.d.xpos[self.box_ids]
        return all(sign * (pts[:, ax] - b).min() >= 0 for ax, b, sign in BOX)

    def flange(self, q):
        self.d.qpos[:6] = q; mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.tool0].copy()

    def fk(self, q):
        self.d.qpos[:6] = q; mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site] + [0, 0, BASE_Z], self.d.site_xmat[self.site].reshape(3, 3).copy()

    def ik(self, q0, pos, R, iters=800):
        q = np.array(q0, float); jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = 0.5 * sum(np.cross(Rc[:, i], R[:, i]) for i in range(3))
            if np.linalg.norm(ep) < 1e-4 and np.linalg.norm(er) < 1e-3:
                return q, True
            mujoco.mj_comPos(self.m, self.d); mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, :6], jr[:, :6]])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), np.concatenate([ep, er]))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return q, False


class Script:
    """Builds the action list: (6 joint deltas, gripper)."""

    def __init__(self, planner):
        self.P = planner; self.q = HOME_Q.copy(); self.grip = 1.0; self.actions = []; self.L = 0.082

    def step(self, dq):
        self.actions.append((np.asarray(dq, float), self.grip)); self.q = self.q + dq

    def hold(self, n, grip=None):
        if grip is not None:
            self.grip = grip
        for _ in range(n):
            self.step(np.zeros(6))

    def move(self, qg):
        dq = qg - self.q
        pts = [self.P.flange(self.q + t * dq) for t in np.linspace(0, 1, 9)]
        length = sum(np.linalg.norm(b - a) for a, b in zip(pts, pts[1:]))
        n = max(1, int(np.ceil(np.abs(dq).max() / VMAX)), int(np.ceil(length / (FLANGE_VMAX * CONTROL_DT))))
        for _ in range(n):
            self.step(dq / n)

    def tcp(self):
        p, R = self.P.fk(self.q); return p + R[:, 2] * self.L

    def goto(self, pos, R):
        q, ok = self.P.ik(self.q, np.asarray(pos) - R[:, 2] * self.L, R)
        if not ok:
            raise RuntimeError("ik")
        if not self.P.safe(q):
            raise RuntimeError("safety box / joint range")
        self.move(q)

    def line(self, pos, R, n=4):
        p0 = self.tcp()
        for t in np.linspace(0, 1, n + 1)[1:]:
            self.goto(p0 + t * (np.asarray(pos) - p0), R)

    def heading(self, d):
        _, Rc = self.P.fk(self.q)
        return d if np.dot(Rc[:2, 1], d[:2]) >= 0 else -np.asarray(d)

    def pick(self, part, kind):
        g = np.array([part["xy"][0], part["xy"][1], 0.0])
        ax = part["axis"]
        d = np.array([ax[1], -ax[0], 0.0]) if kind == "bolt" else np.array([ax[0], ax[1], 0.0])
        R = down_frame(self.heading(d))
        half = 0.035 if kind != "bolt" else 0.03
        pre = float(np.interp(half + 0.015, PAD_Y, PAD_G)); self.L = float(np.interp(half + 0.015, PAD_Y, PAD_Z))
        Lc = float(np.interp(0.012 if kind == "bolt" else half - 0.005, PAD_Y, PAD_Z))
        self.grip = pre
        self.goto(g + [0, 0, 0.16], R)
        gz = 0.024 if kind == "washer" else 0.034
        self.line(np.array([g[0], g[1], gz + (Lc - self.L)]), R, n=4)
        self.hold(8); self.L = Lc; self.hold(14, grip=0.0)
        self.line(np.array([g[0], g[1], 0.26]), R, n=3)
        return R

    def place(self, target_xy, yaw_axis, z, n=5):
        R = down_frame(self.heading(yaw_axis))
        self.line(np.array([target_xy[0], target_xy[1], 0.27]), R, n=n)
        self.line(np.array([target_xy[0], target_xy[1], z]), R, n=3)
        self.hold(4); self.hold(16, grip=1.0)
        self.line(np.array([target_xy[0], target_xy[1], 0.27]), R, n=2)


SURVEY_TCP = np.array([0.66, -0.2, 0.55])
FIX_TOP_LOCAL = np.array([0.0495, 0.0])   # block-top centre in the fixture frame
FIX_TOP_BIAS = np.array([-0.0134, 0.0])       # calibrated (fixture frame)


class ClassicalPolicyV2(Policy):
    """submission_v2: wrist-camera survey (exact extrinsics from FK) -> plan -> stream."""

    def load(self) -> None:
        wd = weights_dir()
        if not wd.is_dir() or not any(wd.iterdir()):
            raise RuntimeError(f"{wd} is missing or empty")
        self.planner = Planner(); self.cam = wv.WristCam(self.planner, BASE_Z)
        q, ok = self.planner.ik(HOME_Q, SURVEY_TCP, down_frame(np.array([0, -1.0, 0])))
        S = Script(self.planner); S.move(q); S.hold(8)
        self.survey = S.actions; self.survey_q = S.q.copy()
        self.plans: dict[str, list] = {}
        print("[classical] submission_v2 loaded", flush=True)

    def plan(self, obs) -> list:
        img = decode(obs["images"]["wrist"])
        q_meas = np.array(obs["proprio"]["joint_pos"], float)
        self.cam.set_q(q_meas)
        nominal_yaw = math.radians(cell.FIXTURE_NOMINAL["yaw_deg"])
        est = wv.fixture_pose(img, self.cam, nominal_yaw)
        if est is None:
            fxy, fyaw = np.array(cell.FIXTURE_NOMINAL["xy"], float), nominal_yaw
        else:
            top, fyaw, _ = est
            c, s = math.cos(fyaw), math.sin(fyaw); off = FIX_TOP_LOCAL + FIX_TOP_BIAS
            fxy = top - np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]])
        parts = wv.find_parts(img, self.cam)
        spec = parse(obs.get("instruction", ""))
        S = Script(self.planner); S.q = self.survey_q.copy()
        used = []
        fx = np.array([math.cos(fyaw), math.sin(fyaw), 0.0])
        for goal in spec["goals"]:
            kind = goal["part"]["kind"]; seat = goal.get("seat")
            if seat not in ("tray", "hex_pocket") or (kind == "bolt" and seat != "tray"):
                continue
            part = pick_part([p for p in parts if p not in used], kind, goal["part"].get("size"))
            if part is None:
                continue
            used.append(part)
            try:
                S.pick(part, kind)
                if seat == "tray":
                    t = FIX["tray"]
                    S.place(fixture_to_world(fxy, fyaw, [0.5 * sum(t["inner_x"]), 0.5 * sum(t["inner_y"])]), fx, 0.15)
                else:
                    pk = next(p for p in FIX["hex_pockets"] if p["id"] == "hex_m30")
                    yaw = fyaw + math.pi / 6
                    S.place(fixture_to_world(fxy, fyaw, pk["xy"]), np.array([math.cos(yaw), math.sin(yaw), 0]),
                            pk["floor_z"] * MM + 0.03)
            except RuntimeError as e:
                print(f"[classical] plan failed: {e}", flush=True)
                break
        S.hold(30)
        return S.actions

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = str(obs["episode_id"]), int(obs["step"])
        n = len(self.survey)
        if step < n:
            acts = self.survey[step:min(step + 16, n)]
        else:
            if ep not in self.plans:
                self.plans = {ep: self.plan(obs)}
            acts = self.plans[ep][step - n:step - n + 16]
        if not acts:
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [float(x) for x in dq], "gripper": float(g)} for dq, g in acts]}


class ClassicalPolicy(Policy):
    def load(self) -> None:
        wd = weights_dir()
        if not wd.is_dir() or not any(wd.iterdir()):
            raise RuntimeError(f"{wd} is missing or empty")
        self.planner = Planner()
        self.cam = Camera("right")
        self.plans: dict[str, list] = {}
        print("[classical] submission_v1 loaded", flush=True)

    def plan(self, obs) -> list:
        img = decode(obs["images"]["right"])
        fxy, fyaw, cyan = fixture_pose(img, self.cam)
        parts = find_parts(img, self.cam, cyan)
        spec = parse(obs.get("instruction", ""))
        S = Script(self.planner)
        used = []
        fy = np.array([-math.sin(fyaw), math.cos(fyaw), 0.0]); fx = np.array([math.cos(fyaw), math.sin(fyaw), 0.0])
        for goal in spec["goals"]:
            kind = goal["part"]["kind"]; seat = goal.get("seat")
            if seat not in ("tray", "hex_pocket") or (kind == "bolt" and seat != "tray"):
                continue  # v1 has no bolt-in-hole / washer-stack skills
            part = pick_part([p for p in parts if p not in used], kind, goal["part"].get("size"))
            if part is None:
                continue
            used.append(part)
            try:
                S.pick(part, kind)
                if seat == "tray":
                    t = FIX["tray"]
                    c = fixture_to_world(fxy, fyaw, [0.5 * sum(t["inner_x"]), 0.5 * sum(t["inner_y"])])
                    S.place(c, fx, 0.15)
                else:
                    pk = next(p for p in FIX["hex_pockets"] if p["id"] == "hex_m30")
                    c = fixture_to_world(fxy, fyaw, pk["xy"])
                    yaw = fyaw + math.pi / 6
                    S.place(c, np.array([math.cos(yaw), math.sin(yaw), 0]), pk["floor_z"] * MM + 0.03)
            except RuntimeError as e:
                print(f"[classical] plan failed: {e}", flush=True)
                break
        S.hold(30)
        return S.actions

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = str(obs["episode_id"]), int(obs["step"])
        if ep not in self.plans:
            self.plans = {ep: self.plan(obs)}
        acts = self.plans[ep][step:step + 16]
        if not acts:
            return {"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [float(x) for x in dq], "gripper": float(g)} for dq, g in acts]}
