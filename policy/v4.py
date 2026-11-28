"""submission_v3: wrist-survey perception -> perceived digital twin (vendored engine) -> rcskills in imagination
-> recorded joint deltas streamed in 16-action chunks. Falls back to the v2 script if the twin cannot plan."""
from __future__ import annotations
import math, re, traceback
import numpy as np
import cv2
from .classical import ClassicalPolicyV2, decode, FIX_TOP_LOCAL, FIX_TOP_BIAS
from .rcmodel import cell
from . import wristvision as wv
from .parse import parse

BOLTS = ("bolt_m16x50", "bolt_m24x70", "bolt_m30x100")
NUTS = ("nut_m24", "nut_m30", "nut_m36")
LYING_LEN = (0.076, 0.104, 0.142)      # blob length of a lying bolt (wrist survey), per size
LEAN_LEN = (0.044, 0.073, 0.106)
FLAT_NUTS = ("nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36")
FLAT_NUT_LEN = (0.022, 0.030, 0.037, 0.0442, 0.0564, 0.0677)
WASHERS = ("washer_m12", "washer_m16", "washer_m20", "washer_m33")
WASHER_LEN = (0.029, 0.036, 0.045, 0.068)
EDGE_NUT_W = (0.025, 0.030, 0.038)
NUT_CORNER_OFFSET = 0.0                # nut body x vs. measured hex corner angle (calibrated below)


def _nearest(v, table):
    return int(np.argmin([abs(v - t) for t in table]))


def blobs(img, cam, xlim=(0.35, 1.05), ylim=(-0.65, 0.05), z=0.012):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] < 70) & (hsv[..., 2] > 140)
    cy = cv2.dilate(wv.cyan_mask(img).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m &= ~cy
    vv, uu = np.mgrid[0:wv.H, 0:wv.W]
    p = cam.to_plane(uu, vv, z)
    m &= (p[..., 0] > xlim[0]) & (p[..., 0] < xlim[1]) & (p[..., 1] > ylim[0]) & (p[..., 1] < ylim[1])
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    out = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 50:
            continue
        pts = p[lab == i][:, :2]
        c = pts.mean(0); ev, evec = np.linalg.eigh(np.cov((pts - c).T) + 1e-9 * np.eye(2))
        L, Wd = 4 * math.sqrt(ev[1]), 4 * math.sqrt(ev[0])
        if Wd < 0.004:
            continue
        ax = evec[:, 1]
        s = (pts - c) @ ax; t = (pts - c) @ np.array([-ax[1], ax[0]])
        hi, lo = s > np.quantile(s, 0.75), s < np.quantile(s, 0.25)
        head = 1.0 if np.ptp(t[hi]) >= np.ptp(t[lo]) else -1.0
        hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2).astype(float)
        seg = np.roll(hull, -1, 0) - hull; ds = np.linalg.norm(seg, axis=1)
        k = max(int(400 * ds.sum() / 0.2), 60)
        u = np.linspace(0, ds.sum(), k, endpoint=False); cs = np.r_[0, np.cumsum(ds)]
        j = np.clip(np.searchsorted(cs, u, side="right") - 1, 0, len(hull) - 1)
        b = hull[j] + seg[j] * ((u - cs[j]) / np.maximum(ds[j], 1e-9))[:, None] - c
        r = np.linalg.norm(b, axis=1); ph = np.arctan2(b[:, 1], b[:, 0])
        c6 = np.sum(r * np.exp(-6j * ph)); hexness = abs(c6) / r.sum()
        out.append(dict(xy=c, axis=ax, length=L, width=Wd, area=float(len(pts)), elong=L / max(Wd, 1e-3),
                        head=ax * head, corner=float(np.angle(c6) / 6), hexness=float(hexness)))
    return out


def fixture_distance(xy, fixture):
    from .twin.rc_twin.tasks.fixture import FixturePose, FIXTURE_SPEC
    from .twin.rc_twin.tasks.tabletop import MM
    pose = FixturePose(*fixture); u, v = pose.to_local(np.r_[xy, 0.0])
    (x0, x1), (y0, y1) = ((a * MM for a in FIXTURE_SPEC["block"]["x"]), (a * MM for a in FIXTURE_SPEC["block"]["y"]))
    return math.hypot(max(x0 - u, u - x1, 0.0), max(y0 - v, v - y1, 0.0)), pose


def classify(bl, fixture):
    """Blob -> part hypothesis dict(kind, state, xy, dir, yaw) or None."""
    d_fix, pose = fixture_distance(bl["xy"], fixture)
    e, L, Wd = bl["elong"], bl["length"], bl["width"]
    h = dict(xy=np.asarray(bl["xy"], float), dir=np.asarray(bl["axis"], float), blob=bl)
    if e < 1.12:
        if bl["hexness"] < 0.03:
            return {**h, "kind": WASHERS[_nearest(L, WASHER_LEN)], "state": "lying", "yaw": 0.0}
        return {**h, "kind": FLAT_NUTS[_nearest(L, FLAT_NUT_LEN)], "state": "lying",
                "yaw": bl["corner"] + NUT_CORNER_OFFSET}
    if e >= 3.2:
        return {**h, "kind": BOLTS[_nearest(L, LYING_LEN)], "state": "lying", "dir": np.asarray(bl["head"], float)}
    if d_fix < 0.05:   # leaning against the fixture: shank tip toward the block
        ctr = np.array([pose.x, pose.y]); a = np.asarray(bl["axis"], float)
        if a @ (ctr - bl["xy"]) < 0:
            a = -a
        return {**h, "kind": BOLTS[_nearest(L, LEAN_LEN)], "state": "leaning", "dir": a, "d_fix": d_fix}
    if bl["area"] < 130 and Wd < 0.02:
        return {**h, "kind": "bolt_m16x50", "state": "standing"}
    return {**h, "kind": NUTS[_nearest(Wd, EDGE_NUT_W)], "state": "on_edge"}


def _size(kind):
    return int(re.match(r"\w+_m(\d+)", kind).group(1))


STAND_W = (0.022, 0.033, 0.045)


def reinterpret(spec, hyps):
    """Use the instruction as a prior: if it names no nut but no bolt was seen, an 'on edge nut' blob is a
    bolt (leaning near the fixture, standing elsewhere)."""
    kinds = {g["part"]["kind"] for g in spec.get("goals", [])} | {"bolt" for g in spec.get("goals", []) if g.get("on")}
    have = {h["kind"].split("_")[0] for h in hyps}
    if "bolt" in kinds and "bolt" not in have and "nut" not in kinds:
        for h in hyps:
            if h["state"] == "on_edge":
                b = h["blob"]
                h.update(kind=BOLTS[_nearest(b["width"], STAND_W)], state="standing")
                break
    return hyps


def select(hyps, goals, n=4):
    """The engine allows 1-4 parts: keep goal parts, then the largest other blobs (obstacles)."""
    ids = {g["part"] for g in goals} | {g["on"] for g in goals if "on" in g}
    keep = [h for h in hyps if h["id"] in ids]
    rest = sorted([h for h in hyps if h["id"] not in ids], key=lambda h: -h["blob"]["area"])
    return keep + rest[:max(0, n - len(keep))]


def map_goals(spec, hyps):
    used, goals, hole_washer = set(), [], {}

    def pick(kind, size=None, prefer=None):
        c = [h for h in hyps if h["kind"].startswith(kind) and h["id"] not in used]
        if not c:
            return None
        if size in ("small", "smaller", "smallest"):
            c.sort(key=lambda h: _size(h["kind"]))
        elif size in ("large", "larger", "largest", "big", "bigger", "biggest"):
            c.sort(key=lambda h: -_size(h["kind"]))
        elif isinstance(size, str) and re.match(r"m\d+", size):
            c.sort(key=lambda h: abs(_size(h["kind"]) - int(size[1:])))
        if prefer:
            c.sort(key=lambda h: h["state"] != prefer)
        return c[0]

    for g in spec.get("goals", []):
        kind = g["part"]["kind"]; h = pick(kind, g["part"].get("size"))
        if h is None:
            continue
        used.add(h["id"]); seat = g.get("seat"); out = {"part": h["id"]}
        if seat == "tray":
            out["seat"] = "tray"
        elif seat == "hole":
            out["seat"] = "bore_m30" if kind == "washer" else f"bore_m{_size(h['kind'])}"
        elif seat == "hex_pocket":
            out["seat"] = f"hex_m{_size(h['kind'])}"
        if g.get("pose") == "standing":
            out["pose"] = "standing"
        if g.get("on") == "bolt":
            b = pick("bolt", prefer="standing")
            if b is None:
                continue
            used.add(b["id"]); out["on"] = b["id"]
        if kind == "washer" and "seat" in out:
            hole_washer[out["seat"]] = h["id"]
        if kind == "bolt" and out.get("seat") in hole_washer:
            out["on"] = hole_washer[out["seat"]]
        goals.append(out)
    return goals


class ClassicalPolicyV4(ClassicalPolicyV2):
    calib = False

    def perceive(self, obs):
        img = decode(obs["images"]["wrist"])
        self.cam.set_q(np.array(obs["proprio"]["joint_pos"], float))
        nominal_yaw = math.radians(cell.FIXTURE_NOMINAL["yaw_deg"])
        est = wv.fixture_pose(img, self.cam, nominal_yaw)
        if est is None:
            fxy, fyaw = np.array(cell.FIXTURE_NOMINAL["xy"], float), nominal_yaw
        else:
            top, fyaw, _ = est
            c, s = math.cos(fyaw), math.sin(fyaw); off = FIX_TOP_LOCAL + FIX_TOP_BIAS
            fxy = top - np.array([c * off[0] - s * off[1], s * off[0] + c * off[1]])
        fixture = (float(fxy[0]), float(fxy[1]), float(fyaw))
        bl = blobs(img, self.cam)
        hyps = []
        for b in bl:
            h = classify(b, fixture)
            if h is not None:
                h["id"] = f"p{len(hyps)}"; hyps.append(h)
        self.last_est = dict(fixture=list(fixture), parts=[
            {k: (np.round(v, 4).tolist() if isinstance(v, np.ndarray) else (round(v, 4) if isinstance(v, float) else v))
             for k, v in {**h["blob"], "kind": h["kind"], "state": h["state"], "dir": h["dir"]}.items()} for h in hyps])
        return fixture, hyps

    def plan(self, obs):
        fixture, hyps = self.perceive(obs)
        if self.calib:
            return []
        try:
            from .twin_plan import build_twin, imagine
            spec = parse(obs.get("instruction", ""))
            hyps = reinterpret(spec, hyps)
            goals = map_goals(spec, hyps)
            if not goals:
                raise RuntimeError("no goals mapped")
            hyps = select(hyps, goals)
            q = np.array(obs["proprio"]["joint_pos"], float)
            env = build_twin(hyps, goals, fixture, q)
            rec, info = imagine(env, 1200 - len(self.survey) - 2)
            self.last_plan = dict(goals=goals, parts=[(h["id"], h["kind"], h["state"]) for h in hyps], **info)
            print(f"[v4] twin plan {self.last_plan}", flush=True)
            if rec and info["success"]:
                g = rec[-1][1]
                return rec + [(np.zeros(6), g)] * 10
        except Exception:
            traceback.print_exc()
        return super().plan(obs)

    def wants_image(self):
        """True when the next /act will need fresh camera frames (harness render skipping only)."""
        st = getattr(self, "_next_step", 0)
        return st >= len(self.survey) and getattr(self, "_ep", None) not in self.plans

    def act(self, obs):
        self._ep = str(obs["episode_id"])
        out = super().act(obs)
        self._next_step = int(obs["step"]) + (len(out["actions"]) if out["type"] == "action_chunk" else 1)
        return out
