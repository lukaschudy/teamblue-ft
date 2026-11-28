"""World-compatible perception from the obs envelope (wrist/left/right JPEGs + joint_pos), sim-trained net.

    from policy.perception import NetPerception
    P = NetPerception()                     # loads $RC_WEIGHTS_DIR/perception/net.pt, cuda if available
    W = P.observe(obs)                      # any step; fixture is fused over calls, parts are remembered
    W.fixture(), W.seats(), W.part_pose("bolt_m16x50") -> (pos (3,), R (3x3 world<-body))
    P.read_goal(obs)                        # {"seats": [...], "moved": [...]} from the goal images
    P.refine(obs, "hex_m30")                # {"xy", "yaw"} seat centre / pocket yaw from a close wrist view

Frames: world = table top z=0 (robot base at z=BASE_Z). Bolt body +x = tip->head; nut/washer +z = hole axis.
"""
from __future__ import annotations
import base64, math, os, time
from dataclasses import dataclass
from pathlib import Path
import cv2, mujoco, numpy as np, torch

from ..rcmodel import cell, embodiment
from .infer import load_net, run_net, estimate as _infer_estimate, refine as _refine, make_seats, solve_fixture
from .kpdefs import KIND, PART_IDS, project

W, H = 640, 360
VIEWS = ("wrist", "left", "right")
# Goal pictures are taken with the arm at HOME (pack a4979fc). Older packs used
# (-0.5729, -1.8367, 1.9775, -1.9350, -1.1251, 1.8863 - TOOL_MOUNT_YAW); pass goal_q= to override.
GOAL_ARM_Q = tuple(embodiment.HOME_Q)


def weights_dir() -> Path:
    return Path(os.environ.get("RC_WEIGHTS_DIR") or "/weights")


def decode(x) -> np.ndarray:
    if isinstance(x, np.ndarray): return x
    if isinstance(x, str): x = base64.b64decode(x)
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(x, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


def _K(fovy):
    f = 0.5 * H / math.tan(math.radians(fovy) / 2); return np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1.0]])


def side_cams():
    """Nominal tripod cameras from cell.json (OpenCV convention: R_wc columns = cam x right, y down, z forward)."""
    out = {}
    for n in ("left", "right"):
        c = cell.CELL["cameras"][n]; x = np.array(c["xyaxes"][:3], float); y = np.array(c["xyaxes"][3:], float)
        x /= np.linalg.norm(x); y -= x * (x @ y); y /= np.linalg.norm(y)
        out[n] = {"K": _K(c["fovy"]), "R_wc": np.column_stack([x, -y, -np.cross(x, y)]),
                  "t_wc": np.array(c["pos"], float) + [0, 0, cell.BASE_Z]}
    return out


class WristFK:
    def __init__(self):
        self.m = embodiment.robot_spec().compile(); self.d = mujoco.MjData(self.m)
        self.cid = self.m.camera("wrist").id; self.K = _K(self.m.cam_fovy[self.cid])

    def __call__(self, q):
        self.d.qpos[:6] = np.asarray(q, float)[:6]; mujoco.mj_kinematics(self.m, self.d); mujoco.mj_camlight(self.m, self.d)
        return {"K": self.K.copy(), "R_wc": self.d.cam_xmat[self.cid].reshape(3, 3) @ np.diag([1.0, -1, -1]),
                "t_wc": self.d.cam_xpos[self.cid] + [0, 0, cell.BASE_Z]}


@dataclass
class FixturePose:
    x: float
    y: float
    yaw: float

    def quat(self):
        return np.array([math.cos(self.yaw / 2), 0.0, 0.0, math.sin(self.yaw / 2)])


def part_rot(kind, state, yaw, axis=None):
    up = np.array([0, 0, 1.0])
    if kind == "bolt":
        x = np.asarray(axis, float) if axis is not None else np.array([math.cos(yaw), math.sin(yaw), 0])
        if state == "standing" and x[2] > 0: x = -x
        if state == "head_up" and x[2] < 0: x = -x
        x = x / np.linalg.norm(x); ref = up if abs(x[2]) < 0.95 else np.array([math.cos(yaw), math.sin(yaw), 0])
        z = ref - x * (ref @ x); z /= np.linalg.norm(z); return np.stack([x, np.cross(z, x), z], 1)
    if state == "on_edge" and axis is not None:
        z = np.asarray(axis, float); z /= np.linalg.norm(z); x = up.copy(); return np.stack([x, np.cross(z, x), z], 1)
    c, s = math.cos(yaw), math.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


class PerceivedWorld:
    """rcskills World interface on perceived poses. `aliases` maps task part names (e.g. 'small_bolt') to part ids."""

    def __init__(self, pose, parts, aliases=None):
        self._pose, self.parts, self.aliases = pose, parts, dict(aliases or {}); self.fixture_info = {}

    def occluded(self):
        """Ids worth another viewpoint: in view but missed in most frames, or fused confidence < NEEDS_VIEW_CONF
        ('fixture' if its fit is weak)."""
        o = [p["part_id"] for p in self.parts if p.get("needs_view", p.get("occluded"))]
        return (["fixture"] if self.fixture_info.get("occluded") else []) + o

    def _find(self, name):
        pid = self.aliases.get(name, name)
        c = [p for p in self.parts if p["part_id"] == pid]
        if not c and pid in ("bolt", "nut", "washer"): c = [p for p in self.parts if KIND[p["part_id"]] == pid]
        if not c: raise KeyError(f"part {name!r} not perceived")
        return max(c, key=lambda p: p["score"])

    def part_pose(self, name):
        p = self._find(name); return np.array(p["pos"], float), p["R"].copy()

    def part_state(self, name):
        return self._find(name)["state"]

    def fixture(self):
        if self._pose is None: raise KeyError("fixture not perceived")
        return FixturePose(*map(float, self._pose))

    def seats(self):
        f = self.fixture()
        try:
            from rc_engine.tasks.fixture import seats_for, FIXTURE_SPEC, FixturePose as FP
            return seats_for(FIXTURE_SPEC, FP(f.x, f.y, f.yaw))
        except ImportError:
            return {k: {kk: vv for kk, vv in v.items() if kk != "in"} for k, v in make_seats(self._pose).items()}


def _circ_median(a):
    return math.atan2(np.median(np.sin(a)), np.median(np.cos(a)))


# Table rest height (m) of each part's body origin by start state, measured in the sim (spread <= 0.6 mm).
REST_Z = {("bolt_m16x50", "lying"): 0.01025, ("bolt_m24x70", "lying"): 0.01551, ("bolt_m30x100", "lying"): 0.01960,
          ("bolt_m16x50", "leaning"): 0.03169, ("bolt_m30x100", "leaning"): 0.06253, ("bolt_m30x100", "standing"): 0.05928,
          ("nut_m12", "flat"): 0.00534, ("nut_m16", "flat"): 0.00734, ("nut_m20", "flat"): 0.00894, ("nut_m24", "flat"): 0.01069,
          ("nut_m30", "flat"): 0.01274, ("nut_m30", "on_edge"): 0.02294, ("washer_m12", "flat"): 0.00125,
          ("washer_m16", "flat"): 0.0015, ("washer_m20", "flat"): 0.0015, ("washer_m33", "flat"): 0.0025}


def snap_rest(parts, cam, gate=0.015):
    """Unseated parts whose height is within `gate` of their known rest height are slid along the wrist-camera ray
    onto that height. Monocular depth error at survey height is mostly along that ray, so this also fixes x/y."""
    C = np.asarray(cam["t_wc"], float); out = []
    for p in parts:
        z0 = REST_Z.get((p["part_id"], p["state"])); X = np.asarray(p["pos"], float)
        if z0 is not None and not p.get("seat") and abs(X[2] - z0) < gate and abs(X[2] - C[2]) > 1e-3:
            p = dict(p, pos=C + (X - C) * (z0 - C[2]) / (X[2] - C[2]))
        out.append(p)
    return out


def _in_view(cam, X, margin=20):
    uv, z = project(cam, np.asarray(X, float)[None])
    return bool(z[0] > 0.05 and margin <= uv[0, 0] <= W - margin and margin <= uv[0, 1] <= H - margin)


NEEDS_VIEW_CONF = 0.7  # on 100 episodes x 2 survey poses: flags 79% of wrong parts, 14% of right ones


def fuse_frames(Es, cluster_m=0.02):
    """Fuse per-frame estimates (dicts from infer.estimate: pose, info, parts, cams) of a static scene.
    Returns (fixture pose or None, fixture info, parts). Each part: id from summed class probabilities, median position,
    score-weighted state vote, conf = mean id probability x visibility, visibility = frames detected / frames in the
    wrist view, occluded = in view but missed in at least half of those frames (or seen once though in view >= 2x)."""
    F = [(np.asarray(E["pose"], float), E.get("info", {}).get("n_wrist", 0)) for E in Es if E.get("pose") is not None]
    pose, finfo = None, {"n_frames": len(Es), "n_est": len(F)}
    if F:
        A = np.array([p for p, _ in F]); pose = np.array([np.median(A[:, 0]), np.median(A[:, 1]), _circ_median(A[:, 2])])
        dxy = np.linalg.norm(A[:, :2] - pose[:2], axis=1) * 1e3
        dyaw = np.degrees(np.abs((A[:, 2] - pose[2] + math.pi) % (2 * math.pi) - math.pi))
        agree = (dxy < 3) & (dyaw < 0.5); nkp = sum(n for _, n in F)
        finfo.update(spread_mm=float(np.median(dxy)), spread_deg=float(np.median(dyaw)), n_agree=int(agree.sum()),
                     n_wrist_kp=int(nkp), conf=float(agree.mean() * min(1.0, nkp / 8.0)))
        finfo["occluded"] = bool(finfo["conf"] < 0.5)
    D = sorted([(k, p) for k, E in enumerate(Es) for p in snap_rest(E["parts"], E["cams"]["wrist"])], key=lambda t: -max(t[1]["probs"]))
    C = []
    for k, p in D:
        x = np.asarray(p["pos"], float)
        for c in C:
            if np.linalg.norm(c["x0"][:2] - x[:2]) < cluster_m and abs(c["x0"][2] - x[2]) < 0.04: c["m"].append((k, p)); break
        else: C.append({"x0": x, "m": [(k, p)]})
    out = []
    for c in C:
        prob = sum(np.asarray(p["probs"], float) for _, p in c["m"]); pid = PART_IDS[int(np.argmax(prob))]
        mem = [(k, p) for k, p in c["m"] if p["part_id"] == pid] or c["m"]
        pos = np.median(np.array([p["pos"] for _, p in mem]), 0)
        votes = {}
        for _, p in mem: votes[p["state"]] = votes.get(p["state"], 0) + max(p["probs"])
        state = max(votes, key=votes.get); best = max([p for _, p in mem if p["state"] == state], key=lambda p: max(p["probs"]))
        fr = {k for k, _ in c["m"]}; nv = sum(1 for k, E in enumerate(Es) if k in fr or _in_view(E["cams"]["wrist"], pos))
        vis = len(fr) / max(nv, 1); pr = float(prob[PART_IDS.index(pid)] / len(c["m"]))
        out.append({"part_id": pid, "pos": pos, "yaw": float(best["yaw"]), "state": state, "seat": best.get("seat"),
                    "R": part_rot(KIND[pid], state, best["yaw"], best.get("axis")), "score": pr, "probs": (prob / prob.sum()).tolist(),
                    "conf": pr * vis, "n_det": len(fr), "n_view": nv,
                    "occluded": bool(nv > 0 and (vis < 0.5 or (len(fr) == 1 and nv >= 2)))})
        out[-1]["needs_view"] = bool(out[-1]["occluded"] or out[-1]["conf"] < NEEDS_VIEW_CONF)
    return pose, finfo, sorted(out, key=lambda p: -p["conf"])


class NetPerception:
    def __init__(self, ckpt=None, device=None, aliases=None, goal_q=GOAL_ARM_Q):
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = load_net(str(ckpt or weights_dir() / "perception" / "net.pt"), self.dev)
        with torch.no_grad(): run_net(self.net, [np.zeros((H, W, 3), np.uint8)] * 3, self.dev)
        self.fk, self.side, self.aliases = WristFK(), side_cams(), aliases
        self.goal_cam = self.fk(goal_q); self.reset()

    def reset(self):
        self.hist, self.mem, self.pose, self.last, self.ms = [], {}, None, None, {}

    def cams(self, joint_pos):
        return {"wrist": self.fk(joint_pos), **self.side}

    def _est(self, imgs, cams, init=None):
        return _infer_estimate(self.net, imgs, cams, self.dev, init=init, use_views=tuple(v for v in VIEWS if v in imgs))

    def observe(self, obs, fuse=True):
        """One estimate from the current three views. Fixture: robust median over all calls since reset()."""
        t0 = time.perf_counter()
        imgs = {v: decode(obs["images"][v]) for v in VIEWS if v in obs.get("images", {})}
        cams = self.cams(obs["proprio"]["joint_pos"])
        E = self._est(imgs, cams, init=self.pose); self.last = E
        if E["pose"] is not None:
            self.hist.append(tuple(map(float, E["pose"])))
        if self.hist:
            Hh = np.array(self.hist if fuse else self.hist[-1:])
            self.pose = (float(np.median(Hh[:, 0])), float(np.median(Hh[:, 1])), _circ_median(Hh[:, 2]))
        for p in snap_rest(E["parts"], E["cams"]["wrist"]):
            k = KIND[p["part_id"]]
            q = {"part_id": p["part_id"], "pos": np.asarray(p["pos"], float), "yaw": float(p["yaw"]), "state": p["state"],
                 "seat": p.get("seat"), "R": part_rot(k, p["state"], p["yaw"], p.get("axis")), "score": float(max(p["probs"])),
                 "probs": p["probs"], "t": len(self.hist)}
            self.mem[(q["part_id"], self._slot(q))] = q
        self.ms = {"net": E["t_net"] * 1e3, "fixture": E["t_fix"] * 1e3, "parts": E["t_parts"] * 1e3,
                   "total": (time.perf_counter() - t0) * 1e3}
        return self.world()

    def _slot(self, q):
        """Same id within 25 mm of a remembered part -> same slot (keeps two identical parts apart)."""
        for (pid, s), r in self.mem.items():
            if pid == q["part_id"] and np.linalg.norm(r["pos"][:2] - q["pos"][:2]) < 0.025: return s
        return len([1 for (pid, _) in self.mem if pid == q["part_id"]])

    def observe_many(self, frames):
        """Fuse several views of a static scene. frames: obs envelopes (each with its own joint_pos); side views
        are used when present. Returns a PerceivedWorld whose parts carry conf / n_det / n_view / occluded, and
        .fixture_info {conf, spread_mm, spread_deg, occluded}. The fused fixture also seeds later observe() calls."""
        t0 = time.perf_counter(); Es = []
        for obs in frames:
            imgs = {v: decode(obs["images"][v]) for v in VIEWS if v in obs.get("images", {})}
            E = self._est(imgs, self.cams(obs["proprio"]["joint_pos"]), init=self.pose); Es.append(E)
            if E["pose"] is not None: self.hist.append(tuple(map(float, E["pose"])))
        self.last = Es[-1] if Es else self.last
        pose, finfo, parts = fuse_frames(Es)
        if pose is not None: self.pose = tuple(map(float, pose))
        for q in parts: q["t"] = len(self.hist); self.mem[(q["part_id"], self._slot(q))] = q
        self.ms = {"total": (time.perf_counter() - t0) * 1e3, "per_frame": (time.perf_counter() - t0) * 1e3 / max(len(Es), 1)}
        Wd = PerceivedWorld(self.pose, parts, self.aliases); Wd.fixture_info = finfo
        return Wd

    def world(self, latest_only=False):
        n = len(self.hist)
        parts = [p for p in self.mem.values() if not latest_only or p["t"] == n]
        return PerceivedWorld(self.pose, sorted(parts, key=lambda p: -p["score"]), self.aliases)

    def read_goal(self, obs, task=None):
        """Target seats + moved part ids from the goal views (goal wrist camera = FK of the fixed goal arm pose)."""
        task = task or ("bolt_to_tray" if "tray" in obs.get("instruction", "").lower() else "bolt_and_nut_to_fixture")
        imgs = {v: decode(obs["goal"][v]) for v in VIEWS if v in obs.get("goal", {})}
        side = {k: v for k, v in (self.last["cams"] if self.last else self.side).items() if k != "wrist"}
        EG = self._est(imgs, {"wrist": self.goal_cam, **side}, init=self.pose)
        seated = [p for p in EG["parts"] if p.get("seat")]
        if task == "bolt_to_tray":
            before = {p["part_id"] for p in self.mem.values() if p.get("seat") == "tray"}
            c = sorted([p for p in seated if p["seat"] == "tray"], key=lambda p: (p["part_id"] in before, KIND[p["part_id"]] != "bolt"))
            return {"seats": ["tray"], "moved": [c[0]["part_id"]] if c else []}
        S, M = [], []
        for kind, pref in (("bolt", "bore"), ("nut", "hex")):
            c = [p for p in seated if KIND[p["part_id"]] == kind and p["seat"].startswith(pref)]
            if c: S.append(c[0]["seat"]); M.append(c[0]["part_id"])
        return {"seats": sorted(S), "moved": sorted(M)}

    def refine(self, obs, seat_id):
        """Close-range wrist view: seat centre xy on the block top + pocket yaw (mod 60 deg)."""
        if self.last is None or self.pose is None: self.observe(obs)
        imgs = {"wrist": decode(obs["images"]["wrist"])}
        E = self._est(imgs, {"wrist": self.fk(obs["proprio"]["joint_pos"])}, init=self.pose)
        if E["pose"] is None: E["pose"] = np.array(self.pose)
        r = _refine(E, E["cams"], seat_id); return {"xy": np.array(r["xy"]), "yaw": float(r["yaw"])}

    def held_offset(self, obs, part_kind, joint_pos=None, seat_id=None):
        """Held part's pose in the palm frame from the hover view; see held.py."""
        from .held import held_offset
        return held_offset(obs, part_kind, joint_pos, seat_id)


_DEFAULT = None

# Wrist survey poses (palm TCP world xyz m, finger direction in xy; tool pointing down), all inside the a4979fc
# safety box (joint-origin margin >= 0.15 m) and J1/J3 ranges. Ranked on 100 sim episodes (ACCURACY.md):
# one pose -> SURVEY_POSES[0]; two -> [0, 1]; three -> all.
SURVEY_POSES = [((0.66, -0.20, 0.55), (0, 1)),    # v2/v3 survey position, tool turned 180 deg (fingers +y)
                ((0.66, -0.20, 0.55), (0, -1)),   # v2/v3 survey pose
                ((0.80, -0.20, 0.50), (0, -1))]


def estimate(wrist_img_rgb, joint_pos, left_img=None, right_img=None):
    """Single-call API (submission_v4). Images: RGB arrays or JPEG bytes/base64; joint_pos: 6 arm joints (rad).
    Returns {fixture: (x, y, yaw) or None, parts: [{kind, state, xy, dir (bolts: unit xy tip->head), yaw, z, conf}],
    ms}. Stateless across calls (no fusion); loads $RC_WEIGHTS_DIR/perception/net.pt once."""
    global _DEFAULT
    if _DEFAULT is None: _DEFAULT = NetPerception()
    return estimate_with(_DEFAULT, wrist_img_rgb, joint_pos, left_img, right_img)

_ENSEMBLE = None

def goal_ensemble():
    """Extra nets for the fixed goal views: $RC_WEIGHTS_DIR/perception/goal_ensemble/*.pt (empty when absent)."""
    global _ENSEMBLE
    if _ENSEMBLE is None:
        _ENSEMBLE = [NetPerception(ckpt=c) for c in sorted((weights_dir() / "perception" / "goal_ensemble").glob("*.pt"))]
    return _ENSEMBLE

def estimate_with(P, wrist_img_rgb, joint_pos, left_img=None, right_img=None):
    t0 = time.perf_counter()
    imgs = {"wrist": decode(wrist_img_rgb)}
    if left_img is not None: imgs["left"] = decode(left_img)
    if right_img is not None: imgs["right"] = decode(right_img)
    E = P._est(imgs, P.cams(joint_pos))
    parts = []
    for p in snap_rest(E["parts"], E["cams"]["wrist"]):
        y = float(p["yaw"]); q = {"kind": p["part_id"], "state": p["state"], "xy": (float(p["pos"][0]), float(p["pos"][1])),
                                  "z": float(p["pos"][2]), "yaw": y, "seat": p.get("seat"), "conf": float(max(p["probs"]))}
        if KIND[p["part_id"]] == "bolt": q["dir"] = (math.cos(y), math.sin(y))
        parts.append(q)
    fx = None if E["pose"] is None else tuple(map(float, E["pose"]))
    return {"fixture": fx, "parts": parts, "ms": (time.perf_counter() - t0) * 1e3}
