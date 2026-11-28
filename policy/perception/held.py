"""In-hand pose of a held part from the pre-descent hover view. The wrist camera is rigid to the palm, so the estimate
needs no camera calibration; joint_pos is only used (FK) to express the bolt axis in the world.

held_offset(obs, part_kind, joint_pos=None) -> dict
  xy_tool        (x, y) m: part origin in the palm frame (gripperframe site, rcskills `r.inhand` convention:
                 x = pad width, y = finger closing axis, z = approach). z_tool: same, along the approach.
  Tp             4x4 part pose in the palm frame (drop-in for rcskills `r.inhand`).
  axis_tilt_deg  bolts: angle between the shank axis and world vertical at this pose (needs joint_pos);
                 axis_tilt_tool_deg: angle between the shank axis and the palm approach axis.
  tilted         bolts: axis_tilt_deg > 10 (bolt not vertical in hand -> do not insert).
  yaw_deg        nuts: hex yaw about the palm approach axis, mod 60 deg, in [-30, 30).
  conf           0..1 from the predicted xy uncertainty sigma_mm (conf 0.5 ~ sigma 0.59 mm).
  ms             runtime.
part_kind: engine part id ('bolt_m16x50', 'nut_m30', 'washer_m33', ...) or 'bolt'/'nut'/'washer'.
Weights: $RC_WEIGHTS_DIR/perception/held.pt (wrist image only; side views are not needed)."""
from __future__ import annotations
import math, os, time
from pathlib import Path
import cv2, base64, mujoco, numpy as np, torch
from ..rcmodel import cell, embodiment
from . import heldnet as HN

ALIAS = {"bolt": "bolt_m24x70", "nut": "nut_m30", "washer": "washer_m33"}
TILT_DEG = 10.0


def _decode(x):
    if isinstance(x, np.ndarray): return x
    if isinstance(x, str): x = base64.b64decode(x)
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(x, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _frame(a, yaw, bolt):
    a = np.asarray(a, float); a /= np.linalg.norm(a)
    r = np.array([math.cos(yaw), math.sin(yaw), 0.0]) if not bolt else np.array([0.0, 0, 1])
    r = r - (r @ a) * a
    if np.linalg.norm(r) < 1e-6: r = np.array([0.0, 1, 0]) - a[1] * a
    r /= np.linalg.norm(r)
    return np.column_stack([a, np.cross(r, a), r]) if bolt else np.column_stack([r, np.cross(a, r), a])


class HeldEstimator:
    def __init__(self, ckpt=None, device=None):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ckpt = ckpt or Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights") / "perception" / "held.pt"
        sd = torch.load(str(ckpt), map_location="cpu")
        self.net = HN.make("dinol" if any(k.startswith("vit.") for k in sd) else "r18")
        self.net.load_state_dict(sd); self.net.eval().to(self.dev)
        if self.dev != "cpu": self.net.half()
        self.m = embodiment.robot_spec().compile(); self.d = mujoco.MjData(self.m)
        self.site = self.m.site(embodiment.GRIPPERFRAME).id
        with torch.no_grad(): self(np.zeros((360, 640, 3), np.uint8), "nut")

    def palm(self, q):
        self.d.qpos[:6] = np.asarray(q, float)[:6]; mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site] + [0, 0, cell.BASE_Z], self.d.site_xmat[self.site].reshape(3, 3).copy()

    @torch.no_grad()
    def __call__(self, wrist, part_kind, joint_pos=None):
        t0 = time.perf_counter(); pid = HN.PIDS.index(ALIAS.get(part_kind, part_kind)); bolt = pid in HN.BOLT
        x = HN.to_t(torch.from_numpy(HN.crop(_decode(wrist))[None]).to(self.dev))
        if self.dev != "cpu": x = x.half()
        o = self.net(x, torch.tensor([pid], device=self.dev)).float()[0]
        mu, sd = self.net.mu[pid].float(), self.net.sd[pid].float()
        m = (o[:HN.ND] * sd + mu).cpu().numpy(); s = (torch.exp(0.5 * o[HN.ND:].clamp(-12, 6)) * sd).cpu().numpy()
        p, a, yaw = HN.decode(m)
        Tp = np.eye(4); Tp[:3, :3] = _frame(a, yaw, bolt); Tp[:3, 3] = p
        sig = 1000 * float(np.linalg.norm(s[:2]))
        out = {"xy_tool": (float(p[0]), float(p[1])), "z_tool": float(p[2]), "Tp": Tp, "sigma_mm": sig,
               "conf": float(math.exp(-0.5 * (sig / 0.5) ** 2) ** 0.5), "yaw_deg": None, "axis_tilt_deg": None,
               "axis_tilt_tool_deg": None, "tilted": None}
        if pid in HN.NUT: out["yaw_deg"] = math.degrees(yaw)
        if bolt:
            out["axis_tilt_tool_deg"] = math.degrees(math.acos(min(1.0, abs(float(a[2])))))
            if joint_pos is not None:
                pp, R = self.palm(joint_pos); w = R @ a
                out["axis_tilt_deg"] = math.degrees(math.acos(min(1.0, abs(float(w[2])))))
                out["tilted"] = out["axis_tilt_deg"] > TILT_DEG
        if joint_pos is not None:
            pp, R = self.palm(joint_pos); out["pos_world"] = tuple(map(float, pp + R @ p))
        out["ms"] = 1000 * (time.perf_counter() - t0); return out


_HELD = None


def held_offset(obs, part_kind, joint_pos=None, seat_id=None):
    """obs: the /act observation envelope (uses images.wrist; joint_pos defaults to proprio.joint_pos)."""
    global _HELD
    if _HELD is None: _HELD = HeldEstimator()
    q = joint_pos if joint_pos is not None else obs["proprio"]["joint_pos"]
    return _HELD(obs["images"]["wrist"], part_kind, q)
