"""submission_v3: wrist-survey perception -> perceived digital twin (vendored engine) -> rcskills in imagination
-> recorded joint deltas streamed in 16-action chunks. Falls back to the v2 script if the twin cannot plan."""
from __future__ import annotations
import math, re, time, traceback
import numpy as np
import cv2
from .classical import ClassicalPolicyV2, decode, FIX_TOP_LOCAL, FIX_TOP_BIAS
from .rcmodel import cell
from . import wristvision as wv
from .parse import parse
from .rcparse.api import parse as rc_parse, resolve as rc_resolve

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


def goal_seats(obs):
    """Fixture seats occupied in the goal views (goal arm pose = HOME), from the net's seat assignment. Seat positions are
    fixed fixture geometry, so this stays reliable when a part's size is misread. With extra goal-ensemble nets, a seat
    counts when a majority of nets see it filled. Empty when unavailable."""
    try:
        from .perception import estimate, estimate_with, goal_ensemble
        g = obs.get("goal") or {}
        if "wrist" not in g:
            return set()
        args = (g["wrist"], list(HOME_Q_V4), g.get("left"), g.get("right"))
        votes = [estimate(*args)] + [estimate_with(P, *args) for P in goal_ensemble()]
        sets = [{p["seat"] for p in E["parts"] if p.get("seat") and p["seat"] != "tray"} for E in votes]
        if len(sets) > 1:
            print(f"[v6] goal-image seats per net {[sorted(x) for x in sets]}", flush=True)
        return {s for s in set().union(*sets) if 2 * sum(s in x for x in sets) > len(sets)}
    except Exception:
        traceback.print_exc()
        return set()

def check_goal_seats(goals, filled, hyps=(), seated_now=()):
    """Retarget a parsed fixture seat that is empty in the goal views to the one unclaimed goal-filled seat of its type."""
    if not filled:
        return goals
    claimed = {g["seat"] for g in goals if g.get("seat")}
    for g in goals:
        s = g.get("seat")
        if not s or s == "tray" or s in filled:
            continue
        c = sorted(f for f in filled if f.split("_")[0] == s.split("_")[0] and f not in claimed)
        if len(c) == 1:
            print(f"[v5] goal image: {g['part']} {s} -> {c[0]}", flush=True)
            claimed.discard(s); g["seat"] = c[0]; claimed.add(c[0])
            h = next((h for h in hyps if h["id"] == g["part"]), None)   # its size was misread: use the seat's part
            if h is not None and h["kind"].split("_")[0] == SEAT_PART[c[0]].split("_")[0] and not g.get("on"):
                h["kind"] = SEAT_PART[c[0]]
    used = {g["part"] for g in goals} | {g["on"] for g in goals if g.get("on")}
    for f in sorted(filled - claimed - {st for _, st, _ in seated_now}):   # goal-filled seat no parsed goal took (its part's size was misread): closest size
        kind = SEAT_PART[f].split("_")[0]
        size = int(f.split("_m")[1])
        c = [h for h in hyps if h["kind"].split("_")[0] == kind and h["id"] not in used and h.get("state") != "seated"]
        if not c:
            continue
        h = min(c, key=lambda h: (abs(_size(h["kind"]) - size), -_size(h["kind"])))
        print(f"[v5] goal image: fill {f} with {h['id']} ({h['kind']})", flush=True)
        goals.append(dict(part=h["id"], seat=f)); used.add(h["id"]); claimed.add(f); h["kind"] = SEAT_PART[f]
    return goals


def resolve_goals(text, hyps, fixture, legacy):
    """New parser (rcparse) grounded on perceived parts; missing slots fall back to the legacy mapping."""
    try:
        from .twin.rc_twin.tasks.fixture import FixturePose, seats_for, FIXTURE_SPEC
        spec = rc_parse(text)
        dets = [dict(id=h["id"], kind=h["kind"].split("_")[0], size=f"M{_size(h['kind'])}",
                     xy=tuple(float(v) for v in h["xy"]), state=h["state"]) for h in hyps]
        seats = seats_for(FIXTURE_SPEC, FixturePose(*fixture))
        scene = dict(tray_xy=tuple(seats["tray"].xy), fixture_xy=tuple(fixture[:2]),
                     seats={k: tuple(v.xy) for k, v in seats.items() if k != "tray"})
        goals, info = rc_resolve(spec, dets, scene)
        out = []
        for i, (g, sg) in enumerate(zip(goals, spec["goals"])):
            d = {k: v for k, v in dict(part=g.part, seat=g.seat, on=g.on, pose=g.pose).items() if v}
            lg = legacy[i] if i < len(legacy) else {}
            for k in ("part", "seat", "on"):
                want = k == "part" or (k in sg) or (k == "on" and "on" in lg)
                if want and k not in d and k in lg:
                    d[k] = lg[k]
            if "part" in d and ("seat" in d or "on" in d):
                out.append(d)
        print(f"[v4] rcparse {spec.get('source')} goals={out} info={info}", flush=True)
        return out or legacy
    except Exception:
        traceback.print_exc()
        return legacy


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
            goals = resolve_goals(obs.get("instruction", ""), hyps, fixture, map_goals(spec, hyps))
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


def on_table(h, fixture):
    """Part still on the table (not in the tray/bore/pocket): blob centre outside the fixture footprint."""
    d, _ = fixture_distance(h["xy"], fixture)
    return d > 0.005 or h["state"] == "leaning"


NET_STATE = {"flat": "lying", "head_up": "standing"}
HOME_Q_V4 = [-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307]


def net_hyps(obs, side=True):
    """Option C net (policy.perception) -> v4 hypotheses; None when the weights/torch are unavailable."""
    from .perception import estimate
    im = obs["images"]
    E = estimate(im["wrist"], obs["proprio"]["joint_pos"], im.get("left") if side else None,
                 im.get("right") if side else None)
    if E["fixture"] is None:
        return None
    hyps = []; seated = []
    for p in E["parts"]:
        if p.get("seat"):
            seated.append((p["kind"], p["seat"], float(p["conf"])))
            continue
        st = NET_STATE.get(p["state"], p["state"]); y = p["yaw"]
        d = np.asarray(p.get("dir", (math.cos(y), math.sin(y))), float)
        if st == "leaning":
            d = -d
        hyps.append(dict(id=f"p{len(hyps)}", kind=p["kind"], state=st, xy=np.asarray(p["xy"], float), dir=d, yaw=y,
                         blob=dict(area=1000.0 * p["conf"], conf=p["conf"], z=p["z"])))
    return E["fixture"], hyps, E["ms"], seated


import os as _os
LAG_TOL = float(_os.environ.get("RC_LAG_TOL", "0.05"))     # rad, real joint_pos vs the twin's after the last chunk
LAG_LOW_Z = 0.15                                           # m, flange height counted as near contact
LAG_CHUNK = int(_os.environ.get("RC_LAG_CHUNK", "4"))
LAG_LOG = bool(_os.environ.get("RC_LAG_LOG"))
HOVER_CHECK = not _os.environ.get("RC_NO_HOVER_CHECK")   # stop at the pre-descent hover, measure the held part, finish
HELD_CONF = 0.5                                          # held_offset confidence needed to use its in-hand position
HELD_MAX_SHIFT = 0.015                                   # m, larger measured shifts are not trusted
HELD_TILT_DEG = 10.0                                     # bolt axis this much further from vertical than planned: lay down


class ClassicalPolicyV4R(ClassicalPolicyV4):
    """submission_v4 with replay-and-retry: run one goal in the twin, execute it on the robot, return to the
    wrist survey pose, re-perceive; a goal whose part is still on the table is re-planned from the new view."""
    MAX_TRIES = 3
    ACT_BUDGET_S = 48.0

    def load(self):
        super().load(); self._cur = None; self.use_net = False
        try:
            import os, torch  # noqa: F401
            wd = os.environ.get("RC_WEIGHTS_DIR", "/weights")
            self.use_net = os.path.isfile(os.path.join(wd, "perception", "net.pt")) and not os.environ.get("RC_NO_NET")
        except Exception as e:
            print(f"[v4r] net perception unavailable: {e}", flush=True)
        self.net_gpu = False
        if self.use_net:   # load the net and warm it up here, so CUDA init is not charged to /act
            try:
                import torch
                from .perception import estimate
                self.net_gpu = torch.cuda.is_available()
                dev = torch.cuda.get_device_name(0) if self.net_gpu else "CPU (no CUDA)"
                t0 = time.time()
                for _ in range(2):
                    estimate(np.zeros((360, 640, 3), np.uint8), list(HOME_Q_V4),
                             np.zeros((360, 640, 3), np.uint8), np.zeros((360, 640, 3), np.uint8))
                print(f"[v4r] perception net on {dev}, warm-up {time.time() - t0:.1f} s", flush=True)
                from .perception import estimate_with, goal_ensemble
                for P in goal_ensemble():
                    estimate_with(P, np.zeros((360, 640, 3), np.uint8), list(HOME_Q_V4),
                                  np.zeros((360, 640, 3), np.uint8), np.zeros((360, 640, 3), np.uint8))
                print(f"[v4r] goal-image ensemble: {1 + len(goal_ensemble())} nets", flush=True)
            except Exception:
                traceback.print_exc(); self.use_net = False
        try:   # parser LLM fallback: load + warm up here (GPU only; on CPU a call takes ~7 s, so rules-only)
            import torch
            from .rcparse import api as rcp
            if torch.cuda.is_available():
                t0 = time.time()
                if rcp._get_llm() is not None:
                    rcp._llm.parse("put the bolt in the tray")
                    print(f"[v4r] parser LLM ready, warm-up {time.time() - t0:.1f} s", flush=True)
            else:
                rcp._llm = False
        except Exception:
            traceback.print_exc()
        if self.use_net:   # tool turned 180 deg at the survey point: the offset wrist camera sees far more
            from .classical import Script, down_frame, SURVEY_TCP, HOME_Q
            q, ok = self.planner.ik(HOME_Q, SURVEY_TCP, down_frame(np.array([0, 1.0, 0])))
            if ok:
                S = Script(self.planner); S.move(q); S.hold(8)
                self.survey = S.actions; self.survey_q = S.q.copy()
        print(f"[v4r] loaded, net perception {self.use_net}, survey steps {len(self.survey)}", flush=True)

    def perceive(self, obs):
        self.seated = []
        if getattr(self, "use_net", False):
            try:
                out = net_hyps(obs, side=self.net_gpu or self.t_act < 25.0)   # CPU fallback: wrist only late on
                if out is not None:
                    fixture, hyps, ms, self.seated = out
                    print(f"[v4r] net {ms:.0f} ms fixture {np.round(fixture, 4)} parts "
                          f"{[(h['kind'], h['state'], np.round(h['xy'], 3).tolist()) for h in hyps]} seated {self.seated}", flush=True)
                    return tuple(fixture), hyps
            except Exception:
                traceback.print_exc()
        return super().perceive(obs)

    def _reset(self, ep):
        self._cur = ep; self.queue = []; self.finished = False; self.tracks = None
        self.fix0 = None; self.t_act = 0.0; self.rounds = []
        from .classical import HOME_Q
        self.q_cmd = np.array(HOME_Q, float)   # the controller's commanded target: HOME + all deltas sent
        self.exp = []; self.exp_last = None; self._round_exp = None; self.pending = None

    def wants_image(self):
        return getattr(self, "_next_step", 0) >= len(self.survey) and not self.queue and not self.finished

    def _pull_back(self, qr):
        """Re-target the controller to where the arm is, open, lift 10 cm, return to the survey pose."""
        from .classical import Script
        acts = []; qv = self.q_cmd.copy()
        while np.abs(qr - qv).max() > 1e-4:
            dq = np.clip(qr - qv, -0.05, 0.05); acts.append((dq, 1.0)); qv = qv + dq
        S = Script(self.planner); S.q = qr.copy(); S.grip = 1.0; S.hold(6, 1.0)
        try:
            p, R = self.planner.fk(qr)
            q_up, ok = self.planner.ik(qr, p + np.array([0, 0, 0.10]), R)
            if ok and self.planner.safe(q_up):
                S.move(q_up)
        except Exception:
            traceback.print_exc()
        S.move(np.asarray(self.survey_q, float)); S.hold(6)
        return acts + list(S.actions)

    def _seated_by_us(self, kind, seat):
        """A track of this kind that our own round put in `seat` (the twin succeeded and the part left the table)."""
        return any(t["done"] and t.get("last_ok") and t["kind"] == kind and t["goal"].get("seat") == seat
                   for t in self.tracks or ())

    def _drop_seated_ghosts(self, table, fixture):
        """The net reads a washer seated over a bore as a standing bolt: drop table parts on such a seat."""
        from .twin.rc_twin.tasks.fixture import FixturePose, seats_for, FIXTURE_SPEC
        seats = seats_for(FIXTURE_SPEC, FixturePose(*fixture))
        xys = [np.asarray(seats[t["goal"]["seat"]].xy) for t in self.tracks or ()
               if t["done"] and t.get("last_ok") and "washer" in t["kind"] and t["goal"].get("seat") in seats]
        return [h for h in table if all(float(np.linalg.norm(np.asarray(h["xy"]) - c)) > 0.025 for c in xys)]

    def finish_round(self, obs, step):
        """At the pre-descent hover: measure the held part from the wrist view, then finish the goal in a twin that
        holds it there. A bolt tilted well off the planned axis is laid down and re-perceived instead."""
        from .twin_plan import finish_from_hover
        P = self.pending; self.pending = None; ck = P["ck"]; tr = P["tr"]
        Tp0 = np.asarray(ck["Tp_pred"], float); Tp = Tp0.copy(); tilted = False; m = None
        try:
            from .perception import held_offset
            m = held_offset(obs, tr["kind"], ck["q_hover"])
            bolt = tr["kind"].startswith("bolt")
            if (bolt or tr["kind"].startswith("washer")) and m["conf"] >= HELD_CONF \
                    and float(np.linalg.norm(m["Tp"][:3, 3] - Tp0[:3, 3])) < HELD_MAX_SHIFT:
                Tp[:3, 3] = m["Tp"][:3, 3]
            if bolt and m.get("axis_tilt_deg") is not None:
                pred = math.degrees(math.acos(min(1.0, abs(float(ck["axis"][2])))))
                tilted = m["axis_tilt_deg"] - pred > HELD_TILT_DEG
        except Exception:
            traceback.print_exc()
        if m is not None:
            print(f"[v7] hover check {tr['kind']} step {step}: shift {1000 * np.linalg.norm(Tp[:3, 3] - Tp0[:3, 3]):.1f} mm "
                  f"conf {m['conf']:.2f} tilt {m.get('axis_tilt_deg')} tilted {tilted} ({m['ms']:.0f} ms)", flush=True)
        remaining = 1200 - step; budget = max(5.0, min(20.0, self.ACT_BUDGET_S - self.t_act - 3.0))
        tries = [(Tp, tilted)] + ([(Tp0, False)] if tilted or not np.allclose(Tp, Tp0) else [])
        for T_, tl in tries:
            try:
                rec, info = finish_from_hover(P["sel"], P["tg"], P["fixture"], ck["q_hover"], ck["part"], T_,
                                              self.survey_q, remaining - 20, budget_s=budget, tilted=tl)
            except Exception:
                traceback.print_exc(); rec, info = [], dict(err="finish build")
            self.rounds.append(("finish", tr["kind"], tl, {k: info.get(k) for k in ("success", "steps", "err", "stop")}))
            print(f"[v7] finish {tr['kind']} tilted {tl} -> {self.rounds[-1][3]}", flush=True)
            if rec and not info.get("stop") and (info.get("success") or info.get("err") is None):
                tr["last_ok"] = bool(info.get("success"))
                if info.get("replan") and tr.get("replans", 0) < 2:
                    tr["replans"] = tr.get("replans", 0) + 1; tr["xy"] = np.asarray(info["replan"]["xy"])
                    tr["h0"] = dict(tr["h0"], xy=list(info["replan"]["xy"]), state="lying")
                self._round_exp = info.get("exp")
                return rec
        self._round_exp = None; tr["last_ok"] = False
        return self._pull_back(np.asarray(ck["q_hover"], float))

    def _find(self, hyps, kind, xy, used):
        c = [h for h in hyps if h["kind"] == kind and h["id"] not in used]
        if not c:
            return None
        return min(c, key=lambda h: float(np.linalg.norm(np.asarray(h["xy"]) - xy)) if xy is not None else 0.0)

    def next_round(self, obs, step):
        from .twin_plan import build_twin, imagine_goal
        remaining = 1200 - step
        fixture, hyps = self.perceive(obs)
        first = self.tracks is None
        if first:
            self.fix0 = fixture
            spec = parse(obs.get("instruction", ""))
            hyps = reinterpret(spec, hyps); self.spec = spec
            goals = resolve_goals(obs.get("instruction", ""), hyps, fixture, map_goals(spec, hyps))
            filled = goal_seats(obs) if self.use_net else set()
            print(f"[v5] goal-image seats {sorted(filled)}", flush=True)
            goals = check_goal_seats(goals, filled, hyps, self.seated)
            base = {g["on"] for g in goals if g.get("on")}
            goals = sorted(goals, key=lambda g: 0 if g["part"] in base else 1)
            byid = {h["id"]: h for h in hyps}
            self.tracks = [dict(goal=g, kind=byid[g["part"]]["kind"], xy=np.asarray(byid[g["part"]]["xy"]),
                                on_kind=byid[g["on"]]["kind"] if g.get("on") in byid else None,
                                tries=0, done=False, h0=dict(byid[g["part"]])) for g in goals if g["part"] in byid]
        else:
            fixture = self.fix0; hyps = reinterpret(self.spec, hyps)
        table = self._drop_seated_ghosts([h for h in hyps if on_table(h, fixture)], fixture)
        q = self.q_cmd.copy()   # plan from the commanded target (deltas accumulate on it, not on joint_pos)
        for tr in self.tracks:
            if tr["done"]:
                continue
            h = byid[tr["goal"]["part"]] if first else self._find(table, tr["kind"], tr["xy"], ())
            seat = tr["goal"].get("seat")
            if not first and seat and any(k == tr["kind"] and st == seat for k, st, _ in self.seated):
                tr["done"] = True; self.rounds.append(("verified", tr["kind"], seat)); continue
            if h is None and not first:   # no positive seat evidence: a near part of another kind (misread), else last seen
                near = [x for x in table if float(np.linalg.norm(np.asarray(x["xy"]) - tr["xy"])) < 0.03]
                if near:
                    h = dict(min(near, key=lambda x: float(np.linalg.norm(np.asarray(x["xy"]) - tr["xy"]))), kind=tr["kind"])
                    table = [x for x in table if x["id"] != h["id"]] + [h]
                if h is None and tr["tries"] == 0:   # never touched: trust the first look (net loses unfamiliar parts)
                    h = dict(tr["h0"], id=f"p{90 + self.tracks.index(tr)}"); table = table + [h]
                self.rounds.append(("unseen", tr["kind"], h is not None))
            if h is None:
                tr["done"] = True; self.rounds.append(("done", tr["kind"])); continue
            if tr["tries"] - tr.get("replans", 0) >= self.MAX_TRIES or remaining < 150 or self.t_act > self.ACT_BUDGET_S:
                tr["done"] = True; self.rounds.append(("give_up", tr["kind"])); continue
            g = {k: v for k, v in tr["goal"].items() if k in ("seat", "pose")}; g["part"] = h["id"]
            seated_on = None
            if tr["on_kind"]:
                o = byid.get(tr["goal"]["on"]) if first else self._find(table, tr["on_kind"], None, (h["id"],))
                if o is None and seat and (any(k == tr["on_kind"] and st == seat for k, st, _ in self.seated)
                                           or self._seated_by_us(tr["on_kind"], seat)):
                    seated_on = dict(id="pw", kind=tr["on_kind"], state="seated", seat=seat, xy=[0.0, 0.0], yaw=0.0,
                                     blob={"area": 0})   # washer already seated over the bore: the twin spawns it there
                    o = seated_on
                if o is not None:
                    g["on"] = o["id"]
                elif "seat" not in g:
                    continue
            unmoved = tr["tries"] >= 1 and float(np.linalg.norm(np.asarray(h["xy"]) - np.asarray(tr["xy"]))) < 0.01
            push = (h["id"],) if unmoved and h.get("state") in ("leaning", "standing") and "bolt" in tr["kind"] else ()
            tr["tries"] += 1; tr["xy"] = np.asarray(h["xy"]); tr["h"] = dict(h)
            try:
                pool = (table if not first else hyps) + ([seated_on] if seated_on else [])
                sel = select(pool, [g])
                tg = [dict(part="pw", seat=seat), g] if seated_on else [g]
                env = build_twin(sel, tg, fixture, q)
                budget = max(5.0, min(25.0, self.ACT_BUDGET_S - self.t_act - 5.0))
                rec, info = imagine_goal(env, self.survey_q, remaining - 20, budget_s=budget, push_first=push,
                                         checkpoint=HOVER_CHECK)
            except Exception:
                traceback.print_exc(); rec, info = [], dict(err="twin build")
            self.rounds.append((tr["kind"], tr["tries"], {k: info.get(k) for k in ("success", "steps", "err", "wall", "stop")}))
            tr["last_ok"] = bool(info.get("success"))
            print(f"[v4r] step {step} goal {g} try {tr['tries']} -> {self.rounds[-1][2]}", flush=True)
            if rec and not info.get("stop") and (info.get("success") or info.get("err") is None):
                if info.get("replan") and tr.get("replans", 0) < 2:   # regrasp split: look again where it was laid
                    tr["replans"] = tr.get("replans", 0) + 1; tr["xy"] = np.asarray(info["replan"]["xy"])
                    tr["h0"] = dict(tr["h0"], xy=list(info["replan"]["xy"]), state="lying")
                self._round_exp = info.get("exp")
                ck = info.get("checkpoint")
                if ck and not info.get("success") and not info.get("replan") and len(rec) == ck["k"]:
                    self.pending = dict(tr=tr, sel=sel, tg=tg, fixture=fixture, ck=ck)
                return rec
            if first:   # twin cannot plan the first goal: whole-episode v4/v2 fallback, open loop
                self.finished = True
                return ClassicalPolicyV4.plan(self, obs)
        self.finished = True
        return [(np.zeros(6), 1.0)] * 10

    def act(self, obs):
        ep, step = str(obs["episode_id"]), int(obs["step"])
        if ep != self._cur:
            self._reset(ep)
        t0 = time.time(); n = len(self.survey)
        if step < n:
            acts = self.survey[step:min(step + 16, n)]
        else:
            qr = np.asarray(obs.get("proprio", {}).get("joint_pos", self.q_cmd), float)
            if self.queue and self.exp_last is not None:
                dev = float(np.abs(qr - self.exp_last).max())
                if LAG_LOG:
                    print(f"[lag] step {step} dev {dev:.4f}", flush=True)
                if dev > LAG_TOL:   # real arm diverged from the twin (unplanned contact, slip): abort and pull back
                    print(f"[v5] lag guard: step {step} real/twin joint divergence {dev:.3f} rad, pulling back", flush=True)
                    self.rounds.append(("lag_abort", step, round(dev, 3)))
                    self.queue = self._pull_back(qr); self.exp = [None] * len(self.queue)
                    self.pending = None
            if not self.queue and not self.finished:
                self._round_exp = None
                try:
                    self.queue = list(self.finish_round(obs, step) if self.pending else self.next_round(obs, step))
                except Exception:
                    traceback.print_exc(); self.finished = True; self.queue = []
                e = list(self._round_exp or [])[:len(self.queue)]
                self.exp = e + [None] * (len(self.queue) - len(e))
            k = 16
            ahead = [x for x in self.exp[:16] if x is not None]
            if any(z < LAG_LOW_Z for _, z in ahead) or len({g for _, g in self.queue[:16]}) > 1:
                k = LAG_CHUNK   # near contact: shorter chunks, so the guard checks more often
            acts = self.queue[:k]; self.queue = self.queue[k:]
            sent = self.exp[:len(acts)]; self.exp = self.exp[len(acts):]
            self.exp_last = sent[-1][0] if sent and sent[-1] is not None else None
        self._next_step = step + max(1, len(acts))
        for dq, _ in acts:
            self.q_cmd += np.clip(np.asarray(dq, float), -0.05, 0.05)
        self.t_act += time.time() - t0
        if not acts:   # finished: hold (whole chunks keep the remaining /act calls cheap)
            acts = [(np.zeros(6), 1.0)] * 16
        return {"type": "action_chunk", "actions": [
            {"type": "joint_delta", "values": [float(x) for x in dq], "gripper": float(g)} for dq, g in acts]}
