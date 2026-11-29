"""Spec-driven skills. Every decision uses the World (perceived poses), never env truth.

Frames: palm = gripperframe site. Columns: x = pad width, y = finger closing axis, z = approach.
"""
from __future__ import annotations
import math
import numpy as np, mujoco
from .core import Runner, World, pad_for_gap, rot_axis, PAD_HALF, VMAX, HUB_Q

UP = np.array([0., 0., 1.])
DEBUG = False
CLOSE_STEPS = 12
OPEN_STEPS = 8
TIP_CLEAR = 0.0015          # pad tip above the table when closed

def unit(v): v = np.asarray(v, float); return v / np.linalg.norm(v)
def down_frame(y):
    y = unit(np.array([y[0], y[1], 0.])); z = np.array([0., 0., -1.]); return np.column_stack([np.cross(y, z), y, z])
def tilt(R, beta):
    """Rotate a palm frame about its finger axis y by beta."""
    return rot_axis(R[:, 1], beta) @ R
def T(p, R): M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M
def inv(M): R, p = M[:3, :3], M[:3, 3]; return T(-R.T @ p, R.T)
def yaw_R(yaw): c, s = math.cos(yaw), math.sin(yaw); return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


HEAD_GRIP = __import__("os").environ.get("RC_HEAD_GRIP", "1") == "1"   # head-up regrasp grips the bolt head
PICK_CAP = __import__("os").environ.get("RC_PICK_CAP", "0") == "1"   # contact speed cap through approach/close/lift
HEAD_ONLY = __import__("os").environ.get("RC_HEAD_ONLY", "1") == "1"   # with HEAD_GRIP: no shank fallback grasps
PRESHAPE_Z = 0.30     # palm height to reach before closing the fingers to a grasp pre-shape
CONTACT_VMAX = float(__import__("os").environ.get("RC_CONTACT_VMAX", "0.40"))  # m/s flange ceiling while tipping/standing a part: contact jolts the real arm past the twin's
NUT_SERVO = __import__("os").environ.get("RC_NUT_SERVO", "1") == "1"   # servo a nut over its pocket axis before letting go
WASHER_LOW = __import__("os").environ.get("RC_WASHER_LOW", "1") == "1"   # carry a washer down a standing bolt's shank before letting go
RESEAT = __import__("os").environ.get("RC_RESEAT", "1") == "1"   # take a bolt let go over its hole again, set it plumb
EDGE_NUT_GRASP_SWEEP = (math.radians(-10), math.radians(10))


def contact_capped(fn):
    """Run a skill with the flange speed ceiling lowered to the `contact_vmax` opt (CONTACT_VMAX)."""
    import functools
    @functools.wraps(fn)
    def run(r, *a, **k):
        o = r.W._opts; old = o.get("speed_limit", None)
        cap = o.get("contact_vmax", CONTACT_VMAX)
        o["speed_limit"] = min(cap, old) if old is not None else cap
        try: return fn(r, *a, **k)
        finally:
            if old is None: o.pop("speed_limit", None)
            else: o["speed_limit"] = old
    return run

class Grasp:
    def __init__(self, g, R, hw, u=0.0, margin=0.012, table=True, table_clearance=TIP_CLEAR):
        self.g, self.R, self.hw, self.u, self.margin = np.asarray(g, float), R, hw, u, margin
        self.pre, Zo = pad_for_gap(hw + margin)
        _, Zc = pad_for_gap(max(hw - 0.002, 0.0))
        self.palm = self.g - R[:, 2] * (Zc + u)
        if table:   # closed pad tip (lowest pad corner) above the table
            low = self._lowest(self.palm, Zc)
            if low < table_clearance: self.palm = self.palm + UP * (table_clearance - low)
        self.Zc = Zc; self.pen = 0.0
    def _lowest(self, palm, Zc):
        R = self.R; c = palm + R[:, 2] * Zc
        return min((c + R @ (PAD_HALF * [a, 0, b]))[2] for a in (-1, 1) for b in (-1, 1))

# ---------------------------------------------------------------- classification
def classify(W: World, name):
    tp = W.part(name); p, R = W.part_pose(name)
    if tp.shape == "bolt":
        az = R[2, 0]   # head direction vertical component
        if abs(az) < math.sin(math.radians(20)): return "lying"
        if abs(az) > math.cos(math.radians(15)): return "standing" if az < 0 else "head_up"
        return "leaning"
    if tp.shape == "nut":
        return "lying" if abs(R[2, 2]) > 0.8 else "on_edge"
    return "lying"

# ---------------------------------------------------------------- grasp generators
def bolt_grasps(W, name, mode="mid"):
    """mid: on the shank middle, approach from above, tilted along the bolt axis when needed (leaning);
    top: near the upper end of a standing bolt; head_up / head_down: tilted grasp for a lying bolt that a
    rotation about the finger axis turns head-up / head-down."""
    tp = W.part(name); p, R = W.part_pose(name); ah = R[:, 0]
    out = []
    if mode in ("mid", "top"):
        g = p + ah * (0.5 * (tp.tip_x + tp.under_head_x) if mode == "mid" else tp.tip_x + 0.014 * np.sign(-ah[2] or 1))
        if mode == "top": g = p + ah * (tp.tip_x + W._opts.get("top_s", 0.022))
        h = np.cross(ah, UP)
        ys = [h, -h] if np.linalg.norm(h) > 0.3 else [yaw_R(k * math.pi / 4)[:, 0] for k in range(8)]
        betas = (0, 20, -20, 35, -35, 50, -50)
        if mode == "mid" and np.linalg.norm(h) > 0.3 and abs(ah[2]) > math.sin(math.radians(20)):
            # leaning shank: approach exactly perpendicular to the stem (tilted 90 deg - elevation from vertical),
            # fingers closing across it; listed first, no penalty
            zn = -unit(UP - (UP @ ah) * ah)
            for y in (unit(h), -unit(h)):
                gr = Grasp(g, np.column_stack([np.cross(y, zn), y, zn]), 0.5 * tp.diameter); gr.pen = 0.0; out.append(gr)
        for y in ys:
            for beta in betas:
                gr = Grasp(g, tilt(down_frame(y), math.radians(beta)), 0.5 * tp.diameter)
                gr.pen = 0.004 * abs(beta); out.append(gr)
        return out
    head_up = mode == "head_up"
    s = W._opts.get("bolt_s", 0.008)
    g = p + ah * ((tp.under_head_x - s) if head_up else (tp.tip_x + W._opts.get("bolt_s_tip", 0.012)))
    ahh = unit(ah * [1, 1, 0])
    if head_up and W._opts.get("head_grip", HEAD_GRIP) and tp.length >= W._opts.get("head_grip_min_len", 0.065):
        # grip the head itself, approach leaning far along the axis (shank pointing away from the palm): one wrist
        # turn leaves the bolt hanging straight down from its head instead of pivoting across the pads
        gh = p + ah * tp.head_local_x
        for beta in W._opts.get("head_betas", (60, 50, 70, 40)):
            b = math.radians(beta)
            for y in (np.cross(ahh, UP), -np.cross(ahh, UP)):
                R0 = down_frame(y); Rt = tilt(R0, b)
                if np.dot(Rt[:, 2], ahh) > 0: Rt = tilt(R0, -b)
                gr = Grasp(gh, Rt, 0.5 * tp.across_flats); gr.pen = 0.003 * abs(beta - 60); out.append(gr)
        if W._opts.get("head_grip_only", HEAD_ONLY): return out   # no reachable head grip: relocate (lay it down head-back)
    for beta in W._opts.get("betas", (45, 35, 55, 25, 65)):
        b = math.radians(beta)
        for y in (np.cross(ahh, UP), -np.cross(ahh, UP)):
            R0 = down_frame(y); Rt = tilt(R0, b)
            # approach leans toward -ah for head_up (palm over the head side), +ah for head_down
            if np.dot(Rt[:, 2], ahh) * (1 if head_up else -1) > 0: Rt = tilt(R0, -b)
            gr = Grasp(g, Rt, 0.5 * tp.diameter); gr.pen = 0.003 * abs(beta - 45); out.append(gr)
    return out

def nut_grasps(W, name, edge_yaw=0.0):
    tp = W.part(name); p, R = W.part_pose(name)
    if abs(R[2, 2]) > 0.8:   # flat: squeeze opposite flats (body ±x rotated by k*60)
        return [Grasp(p, down_frame(rot_axis(R[:, 2], k * math.pi / 3) @ R[:, 0]), 0.5 * tp.across_flats)
                for k in range(6)]
    ax = rot_axis(UP, edge_yaw) @ R[:, 2]  # on edge: squeeze the faces
    return [Grasp(p, down_frame(s * ax), 0.5 * tp.thickness) for s in (1, -1)]

def washer_grasps(W, name):
    tp = W.part(name); p, R = W.part_pose(name)
    table_clearance = -0.2 * tp.thickness if tp.thickness < 0.004 else TIP_CLEAR
    return [Grasp(p, down_frame(yaw_R(k * math.pi / 6)[:, 0]), 0.5 * tp.outer_diameter,
                  margin=0.01, table_clearance=table_clearance) for k in range(12)]

# ---------------------------------------------------------------- pick
class GraspSlip(RuntimeError): pass
class NoGrasp(RuntimeError): pass
class Checkpoint(RuntimeError):
    """Stop the plan at the hover before a final place descent (imagine_goal(checkpoint=True))."""
    def __init__(self, name): super().__init__(f"checkpoint before placing {name}"); self.name = name
class Replan(RuntimeError):
    """Stop the plan here (e.g. a bolt just laid down for a regrasp): the real state must be re-perceived."""
    def __init__(self, name): super().__init__(f"replan after laying down {name}"); self.name = name

def part_radius(tp):
    if tp.shape == "bolt": return 0.5 * (abs(tp.tip_x) + 0.03)
    if tp.shape == "nut": return 0.58 * tp.across_flats
    return 0.5 * tp.outer_diameter

def part_support(W, name, d):
    """Support function of the part's collider cylinders: max over the part of x . d (world)."""
    tp = W.part(name); p, R = W.part_pose(name); d = np.asarray(d, float); best = -1e9
    for c in tp.colliders:
        cc = p + R @ np.array(c.pos); u = R[:, "xyz".index(c.along)]; ud = float(u @ d)
        best = max(best, float(cc @ d) + c.half * abs(ud) + c.radius * math.sqrt(max(0.0, 1.0 - ud * ud)))
    return best

@contact_capped
def push_over(r: Runner, name, dist=0.07):
    """Fallback when no grasp is feasible (part jammed against the fixture, at the edge of the safety box,
    or leaning in a pose every grasp rules out): sweep it along its support (table, tray base or fixture top)
    with the closed fingers, away from the fixture and toward the middle of the work area, so it ends in a
    state a pick skill handles."""
    W = r.W; p, _ = W.part_pose(name); f = W.fixture()
    centre = r.palm(np.array(HUB_Q))[0][:2]; fxy = np.array([f.x, f.y])
    sup = max(0.0, -part_support(W, name, -UP))     # height of what the part rests on
    # resting on the fixture base plate / top: pads clear it (its surface is not flat), thin washers less so
    clr = 0.0015 if W.part(name).shape == "washer" else 0.004
    lift = UP * (sup + clr if sup > 0.002 else 0.0)
    dirs = []
    for k in range(16):
        d = yaw_R(k * math.pi / 8)[:, 0]; e = p[:2] + d[:2] * dist
        away = float(d[:2] @ unit(np.array([*(p[:2] - fxy), 0.]))[:2])
        score = -np.hypot(*(e - centre)) + min(np.hypot(*(e - fxy)), 0.25) + 0.1 * away - edge_pen(e)
        dirs.append((score, d))
    dirs.sort(key=lambda x: -x[0])
    for _, d in dirs:
        back = part_support(W, name, -d) + float(p @ d)   # part extent behind its origin along -d
        for R in (down_frame(np.cross(d, UP)), down_frame(d)):
            g0 = np.array([*(p[:2] - d[:2] * (back + 0.025)), 0.0]); g1 = g0 + d * (dist + 0.025)
            a0, a1 = Grasp(g0, R, 0.0, margin=0.0), Grasp(g1, R, 0.0, margin=0.0)
            p0, p1 = a0.palm + lift, a1.palm + lift
            try:
                q0 = r.solve(p0, R); qa = r.solve(p0 + UP * 0.08, R, ref=q0)
                r.solve(p1, R, allow=(name,), check=False, ref=q0)
            except RuntimeError as e:
                r.log.append(f"push {name}: {e}"); continue
            r.log.append(f"push-over {name} dir {np.round(d[:2], 2)}")
            if DEBUG: print(f"  push-over {name} step {r.steps} from {np.round(p, 3)} dir {np.round(d[:2], 2)} support {sup:.3f}")
            r.grip = 0.0; reach(r, qa); r.line(p0, R)
            r.line(p1, R, allow=(name,), vmax=0.03)
            pl, Rl = r.palm(); r.line(pl + UP * 0.08, Rl, allow=(name,)); r.hold(6)
            return True
    raise NoGrasp(f"push {name}: no feasible push")
class PartDropped(RuntimeError): pass

def check_held(r: Runner, name, tol=0.04):
    """Perceived part far from where the in-hand model puts it: the part fell out of the grasp."""
    p = r.W.part_pose(name)[0]; pc, Rc = r.P.fk(r.env.data.qpos[:6].copy())
    exp = (T(pc, Rc) @ r.inhand)[:3, 3]
    if np.linalg.norm(p - exp) > tol:
        raise PartDropped(f"{name} dropped: {1000*np.linalg.norm(p - exp):.0f} mm from the in-hand model")

def wait_fingers(r: Runner, nmax=14, tol=0.02):
    """Hold until the gripper joints stop moving toward the commanded opening."""
    m = r.env.model
    dofs = [m.jnt_dofadr[j] for j in range(m.njnt) if m.joint(j).name.startswith("gripper")]
    for i in range(nmax):
        if i and np.abs(r.env.data.qvel[dofs]).max() < tol: break
        r.hold(1)

def reach(r: Runner, qg, allow=(), high_z=0.30):
    """Empty-hand joint move to qg; via lifted poses when the direct path hits the fixture or parts."""
    wait_fingers(r)   # plan with the pads where they will be (closing pads reach ~2 cm lower)
    r.P.sync()
    if r.P.path_free(r.q, qg, allow, step=0.02): r.move(qg); return
    pg, Rg = r.palm(qg); p0, R0 = r.palm()
    lifted = lift_route(r, p0, R0, pg, Rg, qg, high_z, lambda qa, qb: r.P.path_free(qa, qb, allow, step=0.02),
                        allow=allow)
    if lifted is None: r.move(qg); return
    q1, q2 = lifted
    r.line(r.palm(q1)[0], R0, allow=allow); r.move(q2); r.line(pg, Rg, allow=allow)

def lift_route(r: Runner, p0, R0, pg, Rg, qg, high_z, free, heights=(0.20, 0.25, 0.30), **kw):
    """Lowest via height (palm z) whose lifted segment is collision-free; falls back to high_z unchecked."""
    for h in sorted({*(z for z in heights if z < high_z), high_z}):
        try:
            q1 = r.solve(np.array([p0[0], p0[1], max(h, p0[2])]), R0, **kw)
            q2 = r.solve(np.array([pg[0], pg[1], max(h, pg[2])]), Rg, ref=qg, **kw)
        except RuntimeError:
            continue
        if h == high_z or free(q1, q2): return q1, q2
    return None

def pick(r: Runner, name, grasps, lift=0.10, approach=0.07):
    """Try grasps (ordered) for IK/collision feasibility, take the cheapest feasible one, execute.
    Returns the Grasp and the modelled in-hand part pose (palm frame)."""
    best = None; g0 = r.grip
    for gr in grasps:
        try:
            pre = gr.palm - gr.R[:, 2] * approach
            r.grip = gr.pre
            qf = r.solve(gr.palm, gr.R, allow=(name,))
            qp = r.solve(pre, gr.R, allow=(name,), ref=qf)
        except RuntimeError as e:
            r.log.append(f"pick {name}: {e}"); continue
        cost = np.abs(qp - r.q).max() + np.abs(qf - qp).max() + gr.pen
        if best is None or cost < best[0] - 1e-3: best = (cost, gr, qp, qf)
    if best is None: raise NoGrasp(f"pick {name}: no feasible grasp; " + " | ".join(r.log[-2:])[:300])
    _, gr, qp, qf = best
    if gr.pre < g0 - 0.05:   # closing pads reach ~2 cm lower: clear the fixture/parts before pre-shaping
        r.grip = g0; p0, R0 = r.palm()
        if p0[2] < PRESHAPE_Z:
            try: r.line(np.r_[p0[:2], PRESHAPE_Z], R0)
            except RuntimeError: pass
    r.grip = gr.pre
    pi, Ri = r.W.part_pose(name)
    reach(r, qp)
    o = r.W._opts; old = o.get("speed_limit")
    if PICK_CAP: o["speed_limit"] = min(CONTACT_VMAX, old) if old is not None else CONTACT_VMAX   # pads meet the part
    try: return _pick_close(r, name, gr, pi, Ri, lift)
    finally:
        if PICK_CAP:
            if old is None: o.pop("speed_limit", None)
            else: o["speed_limit"] = old

SMALL_SQUEEZE = float(__import__("os").environ.get("RC_SMALL_SQUEEZE", "0.004"))   # m per pad past the part face


def hold_grip(tp, gr):
    """Gripper command while holding. Full close (0.0) for most parts; a small nut or a thin washer squeezed at
    full force between the fingertip links sits on a tiny, unstable contact and is ejected or slides out once the
    carry starts (M12 nut: thrown 13 cm in one step at the lift-to-carry turn). Close only SMALL_SQUEEZE past the
    part faces instead: a gentler hold that stays put. RC_SMALL_SQUEEZE=0 restores the full close."""
    small = (tp.shape == "nut" and tp.across_flats <= 0.031) or (tp.shape == "washer" and tp.thickness < 0.004)
    if not small or SMALL_SQUEEZE <= 0:
        return 0.0
    return max(0.0, pad_for_gap(max(gr.hw - SMALL_SQUEEZE, 0.0))[0])


def _pick_close(r: Runner, name, gr, pi, Ri, lift):
    thin = r.W.part(name).shape == "washer"   # pads landing on a thin ring jolt the flange (speed stop)
    r.line(gr.palm, gr.R, allow=(name,), vmax=r.W._opts.get("washer_vdesc", 0.025) if thin else VMAX)
    r.settle()
    p0, R0 = r.W.part_pose(name)
    if np.linalg.norm(p0 - pi) > 0.01 or np.trace(Ri.T @ R0) < 1 + 2 * math.cos(math.radians(10)):
        pl, Rl = r.palm(); r.line(pl - Rl[:, 2] * 0.06, Rl, allow=(name,))
        raise GraspSlip(f"pick {name}: part disturbed during the approach")
    if DEBUG: print(f"  pre-close {name} step {r.steps} axis {np.round(R0[:,0],2)} pos {np.round(p0,3)}")
    r.hold(CLOSE_STEPS, grip=hold_grip(r.W.part(name), gr))
    p, R = r.W.part_pose(name)
    ax = 0 if r.W.part(name).shape == "bolt" else 2
    moved = math.degrees(math.acos(np.clip(abs(R0[:, ax] @ R[:, ax]), -1, 1)))
    if moved > 20 or np.linalg.norm(p - p0) > 0.02:   # knocked over / squeezed out while closing
        r.hold(OPEN_STEPS, grip=1.0); pl, Rl = r.palm(); r.line(pl - Rl[:, 2] * 0.06, Rl, allow=(name,))
        raise GraspSlip(f"pick {name}: part moved {moved:.0f} deg / {1000*np.linalg.norm(p-p0):.0f} mm on closing")
    Tp = inv(T(gr.palm, gr.R)) @ T(p, R)
    gl = gr.R.T @ (gr.g - gr.palm)
    Tp[1, 3] -= gl[1]                     # parallel jaws centre the part between the pads
    r.held = name; r.grasp = gr; r.inhand = Tp
    if DEBUG: print(f"  pick {name} step {r.steps} g {np.round(gr.g,3)} appr {np.round(gr.R[:,2],2)} fingers {np.round(gr.R[:,1],2)} inhand axis {np.round(Tp[:3,0],2)}")
    pl, Rl = r.palm()
    r.line(pl + UP * lift, Rl, allow=(name,))
    if r.W._opts.get("verify_hold", True):
        e = r.env.data; pa, _ = r.W.part_pose(name)
        pc, Rc = e.site_xpos[r.P.site].copy(), e.site_xmat[r.P.site].reshape(3, 3).copy()   # actual (lagging) palm
        if np.linalg.norm(pa - (T(pc, Rc) @ Tp)[:3, 3]) > 0.03:
            r.held = None; r.hold(OPEN_STEPS, grip=1.0)
            raise GraspSlip(f"pick {name}: part not in hand after lift")
    return gr, Tp

def checkpoint(r: Runner, name):
    """Hover just before a final place descent: the twin records the predicted held-part pose here."""
    cb = getattr(r, "on_checkpoint", None)
    if cb is not None and not getattr(r, "_no_cp", False): cb(name)

def no_checkpoint(fn):
    """Intermediate placements (laying a bolt down, standing it up on the table) are not goal checkpoints."""
    import functools
    @functools.wraps(fn)
    def run(r, *a, **k):
        old = getattr(r, "_no_cp", False); r._no_cp = True
        try: return fn(r, *a, **k)
        finally: r._no_cp = old
    return run

def release(r: Runner, name, back=0.08):
    r.settle()
    if DEBUG:
        p, R = r.env.part_pose(name); print(f"  release {name} step {r.steps} pos {np.round(p,3)} axis {np.round(R[:,0],2)} z {np.round(R[:,2],2)}")
    r.hold(OPEN_STEPS, grip=1.0)
    r.held = None
    p, R = r.palm()
    for q in (p - R[:, 2] * back * 0.5 + UP * back * 0.5, p + UP * back * 0.7, p + UP * back * 0.3):
        try:
            r.line(q, R, allow=(name,)); return
        except RuntimeError:
            continue

def expand_rolls(r, targets, axis, keep=2, n=24):
    """Each target re-rolled about the part's symmetry axis (part frame 0=x, 2=z); keep the rolls whose
    palm points most downward and is closest to the current palm orientation."""
    Tin = inv(r.inhand); _, Rc = r.palm(); out = []
    for Tt in targets:
        sc = []
        for k in range(n):
            Rr = rot_axis(np.eye(3)[axis], 2 * math.pi * k / n)
            Tk = Tt.copy(); Tk[:3, :3] = Tt[:3, :3] @ Rr
            Rp = (Tk @ Tin)[:3, :3]
            sc.append((-Rp[2, 2] + 0.5 * np.trace(Rp.T @ Rc) / 3, k, Tk))
        sc.sort(key=lambda x: -x[0]); out += [t for _, _, t in sc[:keep]]
    return out

def place_pose(r: Runner, name, targets, above=0.06, allow=(), release_back=0.08, roll=None, servo_xy=None):
    """targets: candidate world part poses (4x4) at release. Moves the held part above, descends, releases."""
    Tp = r.inhand; best = None
    if roll is not None: targets = expand_rolls(r, targets, roll)
    for i, Tt in enumerate(targets):
        Tpalm = Tt @ inv(Tp); pp, Rp = Tpalm[:3, 3], Tpalm[:3, :3]
        try:
            qf = r.solve(pp, Rp, allow=(name, *allow), held=name)
            qa = r.solve(pp + UP * above, Rp, allow=(name, *allow), held=name, ref=qf)
        except RuntimeError as e:
            r.log.append(f"place {name}: {e}"); continue
        cost = np.abs(qa - r.q).max() + np.abs(qf - qa).max()
        if best is None or cost < best[0] - 1e-3: best = (cost, pp, Rp, qa, i)
    if DEBUG and best is not None:
        Tw = T(best[1], best[2]) @ Tp; print(f"  place target pos {np.round(Tw[:3,3],3)} axis {np.round(Tw[:3,0],2)} palm {np.round(best[1],3)} appr {np.round(best[2][:,2],2)}")
    if best is None and DEBUG:
        from collections import Counter
        print("  place fails:", Counter(str(x)[:90] for x in r.log[-len(targets):]).most_common(4))
    if best is None: raise RuntimeError(f"place {name}: no feasible release pose; " + " | ".join(r.log[-2:])[:300])
    _, pp, Rp, qa, bi = best
    cv = r.W._opts.get("carry_vmax")
    if cv is None: r.goto(pp + UP * above, Rp, allow=(name, *allow), via_z=0.40, ref=qa)
    else:   # Runner.goto with a gentler joint speed: heavy bolts pivot out of the pads on fast swings
        r.P.sync(); qg = r.solve(pp + UP * above, Rp, (name, *allow), name, ref=qa)
        if not r.P.path_free(r.q, qg, (name, *allow), name):
            p0, R0 = r.palm(); r.move(r.solve(np.array([p0[0], p0[1], max(0.40, p0[2])]), R0, (name, *allow), name), cv)
        r.move(qg, cv)
    if r.W._opts.get("drop_check", True): r.settle(nmax=10); check_held(r, name)
    if r.W._opts.get("refresh", r.W.part(name).shape != "washer"):   # re-estimate in-hand pose (heavy bolts slip)
        r.settle(nmax=10)
        p, R = r.W.part_pose(name); pc, Rc = r.palm()
        Tw = targets[bi]; Tn = inv(T(pc, Rc)) @ T(p, R); Td = inv(r.inhand) @ Tn
        ang = math.degrees(math.acos(np.clip((np.trace(Td[:3, :3]) - 1) / 2, -1, 1)))
        if np.linalg.norm(Td[:3, 3]) > 0.003 or ang > 4: r.inhand = Tn
        else: Tw = None
        if Tw is not None:
            Tpalm = Tw @ inv(r.inhand); pp, Rp = Tpalm[:3, 3], Tpalm[:3, :3]
            r.line(pp + UP * above, Rp, allow=(name, *allow))
    checkpoint(r, name)
    for k in range(r.W._opts.get("place_tries", 2)):
        r.line(pp, Rp, allow=(name, *allow))
        if not r.W._opts.get("arrive_check", True): break
        r.settle(nmax=6)
        Tw = T(pp, Rp) @ r.inhand; p = r.W.part_pose(name)[0]
        err = np.linalg.norm(p - Tw[:3, 3])
        if err < r.W._opts.get("arrive_tol", 0.015) or k == r.W._opts.get("place_tries", 2) - 1: break
        if DEBUG: print(f"  {name} {1000*err:.0f} mm off at release pose: back up, re-estimate")
        r.line(pp + UP * above, Rp, allow=(name, *allow)); r.settle(nmax=10)
        check_held(r, name, 0.08)
        pw, Rw = r.W.part_pose(name); pc, Rc = r.palm(); r.inhand = inv(T(pc, Rc)) @ T(pw, Rw)
        Tpalm = targets[bi] @ inv(r.inhand); pp, Rp = Tpalm[:3, 3], Tpalm[:3, :3]
        r.line(pp + UP * above, Rp, allow=(name, *allow))
    if servo_xy is not None:   # the part over its seat axis, not just the palm over its planned pose
        for _ in range(r.W._opts.get("servo_xy_it", 3)):
            r.settle(nmax=10)
            d = np.asarray(servo_xy, float) - r.W.part_pose(name)[0][:2]
            if DEBUG: print(f"  servo_xy {name} off {np.round(1000*d, 2)} mm")
            if np.linalg.norm(d) < r.W._opts.get("servo_xy_tol", 0.0004) or np.linalg.norm(d) > 0.01: break
            pp = pp + np.r_[d, 0.0]; r.line(pp, Rp, allow=(name, *allow), vmax=0.02)
    release(r, name, release_back)


# ---------------------------------------------------------------- held-part collision model
def held_contacts(r: Runner, q, name, Tin, ignore=(), tol=0.001):
    """World geoms (table, fixture, other parts) the held part would penetrate with the arm at q."""
    P = r.P; m, d = P.m, P.d; b = r.env.part_body[name]; a = m.jnt_qposadr[m.body_jntadr[b]]
    keep = d.qpos[a:a + 7].copy()
    d.qpos[:6] = q; mujoco.mj_kinematics(m, d)
    Tw = T(d.site_xpos[P.site].copy(), d.site_xmat[P.site].reshape(3, 3).copy()) @ Tin
    qt = np.zeros(4); mujoco.mju_mat2Quat(qt, Tw[:3, :3].flatten())
    d.qpos[a:a + 3] = Tw[:3, 3]; d.qpos[a + 3:a + 7] = qt
    mujoco.mj_forward(m, d)
    gp = r.env._geom_part; bad = []
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if gp.get(g1) == name: other = g2
        elif gp.get(g2) == name: other = g1
        else: continue
        if P.robot[other] or gp.get(other) == name or gp.get(other) in ignore: continue
        if c.dist < -tol: bad.append(m.geom(other).name or gp.get(other))
    d.qpos[a:a + 7] = keep
    return bad

def path_free_held(r: Runner, qa, qb, name, Tin, step=0.05):
    r.P.sync()
    if not r.P.path_free(qa, qb, (name,), name): return False
    n = max(1, int(np.ceil(np.abs(qb - qa).max() / step)))
    return all(not held_contacts(r, qa + t * (qb - qa), name, Tin) for t in np.linspace(0, 1, n + 1)[1:])

def transfer(r: Runner, qg, name, high_z=0.40):
    """Joint move to qg with the held part; via a lifted pose when the direct path hits something."""
    Tin = r.inhand
    if path_free_held(r, r.q, qg, name, Tin): r.move(qg); return
    pg, Rg = r.palm(qg); p0, R0 = r.palm()
    lifted = lift_route(r, p0, R0, pg, Rg, qg, high_z, lambda qa, qb: path_free_held(r, qa, qb, name, Tin),
                        heights=(0.25, 0.30, 0.35), allow=(name,), held=name)
    if lifted is None: r.move(qg); return
    q1, q2 = lifted
    r.line(r.palm(q1)[0], R0, allow=(name,)); r.move(q2); r.line(pg, Rg, allow=(name,))

# ---------------------------------------------------------------- bolt insertion
def pinched(r: Runner, name):
    """True while the part touches both finger pads (still held, possibly rotated in the grasp)."""
    e = r.env; m, d = e.model, e.data; gp = e._geom_part; side = set()
    for c in d.contact[:d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        other = g2 if gp.get(g1) == name else g1 if gp.get(g2) == name else None
        if other is None: continue
        n = m.geom(other).name or ""
        if "left" in n: side.add("l")
        elif "right" in n: side.add("r")
    return len(side) == 2

def insert_bolt(r: Runner, name, seat, rest, on=None):
    """Head-up bolt into a vertical hole: pick a release pose whose pads clear the fixture, move above the
    mouth (tip clear of the top face), servo the measured in-hand pose onto the hole axis, descend, release."""
    W = r.W; tp = W.part(name); o = W._opts
    shank = tp.under_head_x - tp.tip_x
    clear = o.get("tip_clear", 0.012)
    rises = o.get("ins_rises", (0.02, 0.03, 0.04, 0.05, 0.06, 0.07))
    nyaw = o.get("ins_nyaw", 16)
    base = seat_targets_bolt(W, name, seat, rest, True, 0.0, nyaw)
    centre = np.array(seat.xy, float)
    if on:   # through a washer: aim between the measured washer bore and the hole so both clear
        centre = (1 - o.get("washer_w", 0.5)) * centre + o.get("washer_w", 0.5) * W.part_pose(on)[0][:2]
        for Tt in base: Tt[:2, 3] += centre - np.array(seat.xy)
    Tin = r.inhand; best = None
    for i, Tt in enumerate(base):
        def palm_at(rise, Tt=Tt):
            Tp = Tt.copy(); Tp[2, 3] += rise; M = Tp @ inv(Tin); return M[:3, 3], M[:3, :3]
        try:
            pa, Ra = palm_at(shank + clear)
            qa = r.solve(pa, Ra, allow=(name,), held=name)
        except RuntimeError as e:
            r.log.append(f"ins above: {e}"); continue
        if held_contacts(r, qa, name, Tin): r.log.append("ins above: held hits"); continue
        qr = None
        for rise in rises:
            pr, Rr = palm_at(rise)
            try: qr = r.solve(pr, Rr, allow=(name,), held=name, ref=qa); break
            except RuntimeError as e: r.log.append(f"ins rel: {e}")
        if qr is None: continue
        cost = np.abs(qa - r.q).max() + np.abs(qr - qa).max() + 2.0 * rise
        if best is None or cost < best[0]: best = (cost, i, rise, qa)
    if best is None: raise RuntimeError("insert: no feasible pose; " + " | ".join(map(str, r.log[-3:]))[:300])
    _, i, rise, qa = best
    Tt = base[i]
    if DEBUG: print(f"  insert yaw#{i} rise {rise:.3f} step {r.steps}")
    transfer(r, qa, name)
    def servo(h, it=o.get("servo_it", 4), tol=0.0008):
        for _ in range(it):
            r.settle(nmax=10)
            p, R = W.part_pose(name); pc, Rc = r.palm()
            if np.linalg.norm(p - (T(pc, Rc) @ r.inhand)[:3, 3]) > 0.03 and not pinched(r, name):
                r.held = None; r.hold(OPEN_STEPS, grip=1.0); pl, Rl = r.palm(); r.line(pl + UP * 0.06, Rl)
                raise GraspSlip(f"insert {name}: part lost from the hand")
            r.inhand = inv(T(pc, Rc)) @ T(p, R)
            tip = p + R[:, 0] * tp.tip_x; uh = p + R[:, 0] * tp.under_head_x
            err = max(np.linalg.norm(tip[:2] - centre), np.linalg.norm(uh[:2] - centre))
            tilt = math.degrees(math.acos(np.clip(R[2, 0], -1, 1)))
            Tp = Tt.copy(); Tp[2, 3] += h; M = Tp @ inv(r.inhand)
            if DEBUG: print(f"    servo h {h:.3f} err {1000*err:.1f}mm tilt {tilt:.1f} dz {1000*(M[2,3]-pc[2]):.1f}")
            if err < tol and tilt < 1.0 and abs(M[2, 3] - pc[2]) < 0.003: return
            r.line(M[:3, 3], M[:3, :3], allow=(name,))
    servo(shank + clear)
    checkpoint(r, name)
    mouth = shank + max(o.get("mouth_clear", 0.004), rest - seat.top_z + 0.003)  # tip just over the mouth / washer
    if o.get("servo_mouth", True):
        Tp = Tt.copy(); Tp[2, 3] += mouth; M = Tp @ inv(r.inhand)
        r.line(M[:3, 3], M[:3, :3], allow=(name,))
        servo(mouth, it=3, tol=0.0006)
    Tp = Tt.copy(); Tp[2, 3] += rise; M = Tp @ inv(r.inhand)
    r.line(M[:3, 3], M[:3, :3], allow=(name,), vmax=o.get("ins_vmax", 0.03))
    if o.get("servo_low", False): servo(rise, it=2, tol=0.0012)
    # Reseat only where it can count: the engine ends the episode 6 steps after the last goal is met, before
    # the pads could come back. Only the M16 (50 mm): measured on 7eee4ca, M24s reseated came out no better
    # (q 0.92 -> 0.90) and an M30 lands plumb (its error is aim, not tilt).
    reseat = not on and o.get("reseat", RESEAT) and tp.length <= o.get("reseat_max_len", 0.055)
    if not reseat:
        release(r, name, o.get("ins_back", 0.08)); return
    old = getattr(r, "ignore_done", False); r.ignore_done = True   # a one-goal twin round is "over" once it is met
    try:
        release(r, name, o.get("reseat_back", 0.03)); reseat_bolt(r, name, seat)
    finally:
        r.ignore_done = old

def reseat_bolt(r: Runner, name, seat):
    """A bolt let go ~40 mm over its hole (the tilted pads keep it from going lower) lands on the 45 deg chamfer
    tilted 1-2 deg, its tip 1-1.8 mm off the axis, and friction holds it there. Take the head again from straight
    above, pad tips just over the top face, ease it back up off the chamfer and let it go: it settles plumb."""
    W = r.W; o = W._opts; tp = W.part(name)
    _, Zc = pad_for_gap(0.5 * tp.across_flats)
    pre = pad_for_gap(tp.across_flats / math.sqrt(3.0) + o.get("reseat_open", 0.006))[0]   # corners + 6 mm a side
    c = np.array([seat.xy[0], seat.xy[1], seat.top_z + o.get("reseat_tip", 0.002) + Zc + PAD_HALF[2]])
    _, Rc = r.palm(); y0 = math.atan2(Rc[1, 1], Rc[0, 1])
    for k in (0, 1, -1, 2, -2, 3):   # finger axis nearest the current one whose pads clear the neighbours
        Rg = down_frame([math.cos(y0 + k * math.pi / 6), math.sin(y0 + k * math.pi / 6), 0.0])
        try:
            r.solve(c, Rg, allow=(name,)); r.solve(c + UP * 0.03, Rg, allow=(name,)); break
        except RuntimeError:
            continue
    else:
        r.log.append(f"reseat {name}: no clear pad yaw"); return
    try:
        r.grip = pre
        r.goto(c + UP * 0.03, Rg, allow=(name,), via_z=0.3)
        r.line(c, Rg, allow=(name,), vmax=0.03)
        r.settle(); r.hold(o.get("reseat_close", 6), grip=0.0)   # closing, the pads drag the head ~1.5 mm down the chamfer
        r.line(c + UP * o.get("reseat_lift", 0.002), Rg, allow=(name,), vmax=0.02); r.settle()   # unload it
        r.hold(o.get("reseat_open_steps", 4), grip=pre)
        r.line(c + UP * 0.05, Rg, allow=(name,))
    except RuntimeError as e:
        r.log.append(f"reseat {name}: {e}")

# ---------------------------------------------------------------- reorient helpers
def topple_nut(r: Runner, name):
    """Push an on-edge nut over onto a face (closed gripper sweeps through its top along its axis)."""
    tp = r.W.part(name); p, R = r.W.part_pose(name); ax = unit(R[:, 2] * [1, 1, 0])
    best = None
    for s in (1, -1):
        d = s * ax
        Rg = down_frame(d)   # pads' broad face pushes
        h = r.W._opts.get("topple_h", 0.68) * tp.across_flats
        start = p - d * (tp.thickness / 2 + 0.03); start[2] = 0
        _, Zc = pad_for_gap(0.0)
        pal = lambda pt, z: np.array([pt[0], pt[1], z + Zc + PAD_HALF[2]])
        try:
            r.grip = 0.0
            q0 = r.solve(pal(start, h), Rg)
            cost = np.abs(q0 - r.q).max()
        except RuntimeError:
            continue
        if best is None or cost < best[0]: best = (cost, d, Rg, start, h, pal)
    if best is None: raise RuntimeError("topple: infeasible")
    _, d, Rg, start, h, pal = best
    r.grip = 0.0
    r.goto(pal(start, h) + UP * 0.08, Rg, via_z=0.4)
    r.line(pal(start, h), Rg)
    r.settle()
    end = start + d * (tp.thickness + r.W._opts.get("topple_d", 0.07))
    r.line(pal(end, h), Rg, allow=(name,), vmax=0.03)
    r.settle()
    pl, Rl = r.palm(); r.line(pl + UP * 0.08, Rl)
    r.hold(8); _settle_part(r, name)

def topple_bolt(r: Runner, name):
    """Knock a short bolt standing on its head over (closed gripper pushes its upper shank toward free table
    in the middle of the work area): avoids a top grasp + lay-down whose low wrist leaves the safety box."""
    W = r.W; tp = W.part(name); p, R = W.part_pose(name); f = W.fixture()
    top = float((p + R[:, 0] * tp.tip_x)[2]); rad = part_radius(tp)
    centre = r.palm(np.array(HUB_Q))[0][:2]; fxy = np.array([f.x, f.y])
    h = W._opts.get("topple_bh", 0.6) * top
    _, Zc = pad_for_gap(0.0)
    pal = lambda pt: np.array([pt[0], pt[1], h + Zc + PAD_HALF[2]])
    dirs = []
    for k in range(16):
        d = yaw_R(k * math.pi / 8)[:, 0]; e = p[:2] + d[:2] * tp.length
        dirs.append((-np.hypot(*(e - centre)) + 0.5 * min(np.hypot(*(e - fxy)), 0.22) - edge_pen(e), d))
    dirs.sort(key=lambda x: -x[0])
    for _, d in dirs:
        Rg = down_frame(d)
        start = p - d * (rad + 0.03); end = p + d * (rad + W._opts.get("topple_bd", 0.05))
        try:
            r.grip = 0.0
            q0 = r.solve(pal(start), Rg); qa = r.solve(pal(start) + UP * 0.08, Rg, ref=q0)
            r.solve(pal(end), Rg, allow=(name,), check=False, ref=q0)
        except RuntimeError: continue
        if DEBUG: print(f"  topple bolt {name} step {r.steps} dir {np.round(d[:2], 2)}")
        r.grip = 0.0; reach(r, qa); r.line(pal(start), Rg); r.settle()
        r.line(pal(end), Rg, allow=(name,), vmax=0.03); r.settle()
        pl, Rl = r.palm(); r.line(pl + UP * 0.08, Rl, allow=(name,))
        r.hold(8); _settle_part(r, name)
        return
    raise RuntimeError("topple bolt: infeasible")

def pinch_frame(y):
    """Palm frame with the fingers along y (e.g. a leaning nut's axis) and the approach as close to straight
    down as is perpendicular to y; equals down_frame(y) for a horizontal y."""
    y = unit(y); z = unit(-UP + (UP @ y) * y); return np.column_stack([np.cross(y, z), y, z])

def nut_vertices(tp):
    """Hex prism corners in the nut body frame (axis z, flat normals body ±x rotated k*60 deg)."""
    rc = tp.across_flats / math.sqrt(3.0)
    return np.array([[rc * math.cos(math.radians(30 + 60 * k)), rc * math.sin(math.radians(30 + 60 * k)), sz * 0.5 * tp.thickness]
                     for k in range(6) for sz in (-1, 1)])

@contact_capped
def tip_nut(r: Runner, name):
    """Lay an on-edge nut flat: pinch its faces high up (pad tips well above the table), tilt it about the pad
    width axis, set its lowest corner on the table, open a little and back the pads out so it falls on a face."""
    W = r.W; o = W._opts; tp = W.part(name); p, R = W.part_pose(name); a = unit(R[:, 2] * [1, 1, 0])
    AF = tp.across_flats; tipz = o.get("tip_grasp_z", 0.4) * AF
    grasps = []
    for s in (1, -1):
        gr = Grasp(p, pinch_frame(s * R[:, 2]), 0.5 * tp.thickness)
        need = tipz + gr.Zc + PAD_HALF[2] - gr.palm[2]   # raise the pads along the approach axis
        if need > 0: gr.palm = gr.palm - gr.R[:, 2] * need / max(-gr.R[2, 2], 0.5)
        grasps.append(gr)
    gr, _ = pick(r, name, grasps, lift=o.get("tip_lift", 0.03))
    r.settle()
    pn, Rn = W.part_pose(name); pc, Rc = r.palm(); Tp = inv(T(pc, Rc)) @ T(pn, Rn); r.inhand = Tp
    f = W.fixture(); away = unit(np.array([p[0] - f.x, p[1] - f.y, 0.]))
    th = math.radians(o.get("tip_deg", 55)); z0 = o.get("tip_z", 0.002); V = nut_vertices(tp)
    cands = []
    for k in range(12):
        Rd = down_frame(yaw_R(k * math.pi / 6)[:, 0])
        for sg in (1, -1):
            Rp = rot_axis(Rd[:, 0], sg * th) @ Rd
            Rw = Rp @ Tp[:3, :3]; Vw = V @ Rw.T; lo = Vw[np.argmin(Vw[:, 2])]
            n = Rw[:, 2] if Rw[2, 2] < 0 else -Rw[:, 2]; fd = unit(n * [1, 1, 0])
            corner = p[:2] - fd[:2] * 0.5 * AF
            c = np.array([corner[0] - lo[0], corner[1] - lo[1], z0 - lo[2]])
            Tpalm = T(c, Rw) @ inv(Tp)
            cands.append((-float(fd @ away), Tpalm))
    best = None
    for pen, Tpalm in cands:
        pp, Rp = Tpalm[:3, 3], Tpalm[:3, :3]
        try:
            qf = r.solve(pp, Rp, allow=(name,), held=name)
            qa = r.solve(pp + UP * 0.04, Rp, allow=(name,), held=name, ref=qf)
            pb = pp - Rp[:, 2] * o.get("tip_back", 0.05)   # back-out poses must be reachable inside the safety box
            r.solve(pb, Rp, ref=qf, check=False); r.solve(pb + UP * 0.05, Rp, ref=qf, check=False)
        except RuntimeError as e:
            r.log.append(f"tip {name}: {e}"); continue
        cost = np.abs(qa - r.q).max() + np.abs(qf - qa).max() + 0.5 * pen
        if best is None or cost < best[0]: best = (cost, pp, Rp, qa)
    if best is None: raise RuntimeError("tip: infeasible; " + " | ".join(r.log[-2:])[:300])
    _, pp, Rp, qa = best
    r.goto(pp + UP * 0.04, Rp, allow=(name,), via_z=0.3, ref=qa)
    r.line(pp, Rp, allow=(name,))
    r.settle()
    if DEBUG: print(f"  tip release step {r.steps} nut z {np.round(r.env.part_pose(name)[1][:,2],2)}")
    r.hold(o.get("tip_open", 4), grip=gr.pre)
    r.held = None
    r.line(pp - Rp[:, 2] * o.get("tip_back", 0.05), Rp, allow=(name,))
    r.line(pp - Rp[:, 2] * 0.05 + UP * 0.05, Rp, allow=(name,))
    r.hold(o.get("tip_wait", 3), grip=1.0)
    prev = W.part_pose(name); calm = 0
    for _ in range(o.get("tip_settle", 24)):          # wait until the nut stops rocking
        r.hold(1); cur = W.part_pose(name)
        moving = np.linalg.norm(cur[0] - prev[0]) > 3e-4 or abs(cur[1][:, 2] @ prev[1][:, 2]) < math.cos(math.radians(0.5))
        calm = 0 if moving else calm + 1; prev = cur
        if calm >= 2: break
    if DEBUG: print(f"  tip done step {r.steps} true z {np.round(r.env.part_pose(name)[1][:,2],2)} perceived {np.round(W.part_pose(name)[1][:,2],2)} pos {np.round(r.env.part_pose(name)[0],3)}")

def bolt_pose_axis(tp, centre_xy, axis, low_z):
    """Bolt pose with head direction `axis`, its lowest end at low_z, its middle over centre_xy."""
    axis = unit(axis); y = unit(np.cross(UP, axis)) if abs(axis[2]) < 0.99 else np.array([0, 1., 0])
    R = np.column_stack([axis, y, np.cross(axis, y)])
    mid = 0.5 * (tp.head_local_x + 0.5 * tp.head_height + tp.tip_x)
    half = 0.5 * (tp.length + tp.head_height)
    zc = low_z + half * abs(axis[2]) + 0.5 * tp.across_flats * math.sqrt(max(0.0, 1 - axis[2] ** 2))
    c = np.array([centre_xy[0], centre_xy[1], zc]) - axis * mid
    return T(c, R)

def edge_pen(xy):
    """Penalty for table spots near the protective-stop box edges (right plane, far reach), where the
    tilted / top grasps of a later regrasp put a wrist joint outside the box."""
    rr = float(np.hypot(*xy[:2]))
    return 8.0 * (max(0.0, -0.42 - xy[1]) + max(0.0, xy[1] - 0.32) + max(0.0, rr - 0.82) + max(0.0, 0.36 - rr))

def lay_spots(r: Runner, name, gx, away, d0):
    """Candidate lay-down spots: away from the fixture, ranked by clearance from the other parts."""
    W = r.W; f = W.fixture(); fxy = np.array([f.x, f.y])
    others = [W.part_pose(n)[0][:2] for n in r.env._parts if n != name]
    rmin = float(np.hypot(*(gx[:2] + away[:2] * d0 - fxy))) - 0.01
    cands = []
    for d in (d0, d0 + 0.04, d0 + 0.08):
        for a in (0, 30, -30, 60, -60, 90, -90):
            sp = gx[:2] + (yaw_R(math.radians(a)) @ away)[:2] * d
            if np.hypot(*(sp - fxy)) < rmin: continue
            clr = min((float(np.hypot(*(sp - o))) for o in others), default=1.0)
            cands.append((-min(clr, 0.11) + 0.2 * (d - d0) + 0.0005 * abs(a) + edge_pen(sp), sp))
    cands.sort(key=lambda c: c[0])
    return [c[1] for c in cands]

def regrasp_yaws(r: Runner, name, spot, want):
    """Head directions (yaw index k of 8) at `spot` from which a `want` grasp of the lying bolt is feasible
    (near the safety box edges only some of them leave the tilted regrasp inside it)."""
    W = r.W; tp = W.part(name); ok = []
    for k in range(8):
        Tb = bolt_pose_axis(tp, spot, yaw_R(k * math.pi / 4)[:, 0], 0.0)
        W.part_pose = lambda n, _T=Tb, _f=type(W).part_pose.__get__(W): (_T[:3, 3].copy(), _T[:3, :3].copy()) if n == name else _f(n)
        try:
            for gr in bolt_grasps(W, name, want):
                try:
                    q = r.solve(gr.palm, gr.R, allow=(name,))
                    r.solve(gr.palm - gr.R[:, 2] * 0.07, gr.R, allow=(name,), ref=q)
                    ok.append(k); break
                except RuntimeError: continue
        finally: del W.part_pose
    return ok

@no_checkpoint
@contact_capped
def lay_down_bolt(r: Runner, name, want=None):
    """Put a held bolt down lying (head slightly low) on free table near where it was picked, clear of the
    fixture and the other parts so the re-grasp has room. want: the in-hand orientation the next grasp needs;
    head directions from which it is infeasible are skipped."""
    tp = r.W.part(name); f = r.W.fixture(); gx = r.grasp.g
    away = unit(np.array([gx[0] - f.x, gx[1] - f.y, 0.]))
    dist = float(np.hypot(gx[0] - f.x, gx[1] - f.y))
    d0 = max(0.06, r.W._opts.get("lay_r", 0.28) - dist)
    err = None; done = False
    # a short bolt laid flat needs the palm (and wrist 2/3) near the table: below the safety box bottom on
    # some branches, so fall back to releasing it a little higher (it drops a few cm and lies down)
    for lz in r.W._opts.get("lay_lz", (0.006, 0.03, 0.05)):
        for spot in lay_spots(r, name, gx, away, d0)[:6]:
            ks = range(8)
            if want and r.W._opts.get("lay_check", True):
                ks = regrasp_yaws(r, name, spot, want)
                if not ks: continue
            targets = []
            for k in ks:
                hd = yaw_R(k * math.pi / 4)[:, 0]
                for e in (0, 15, 30, 45):
                    if e and np.dot(hd[:2], away[:2]) > 0.3: continue   # the tip falls away from the fixture
                    ax = math.cos(math.radians(e)) * hd - math.sin(math.radians(e)) * UP
                    targets.append(bolt_pose_axis(tp, spot, ax, lz))
            try: place_pose(r, name, targets, above=0.04, roll=0); done = True; break
            except RuntimeError as e: err = e
        if done: break
    else:
        if want: return lay_down_bolt(r, name)
        raise err
    r.hold(12)

# ---------------------------------------------------------------- targets
def seat_targets_bolt(W, name, seat, rest_z, head_up=True, rise=0.012, nyaw=12):
    tp = W.part(name)
    Rx = np.array([[0, 0, -1.], [0, 1, 0], [1, 0, 0]]) if head_up else np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]])
    out = []
    for k in range(nyaw):
        R = yaw_R(2 * math.pi * k / nyaw) @ Rx
        if head_up:
            pos = np.array([seat.xy[0], seat.xy[1], rest_z + rise]) - R[:, 0] * tp.under_head_x
        else:  # head down, head end at rest_z + rise
            pos = np.array([seat.xy[0], seat.xy[1], rest_z + rise]) - R[:, 0] * (tp.head_local_x + 0.5 * tp.head_height)
        out.append(T(pos, R))
    return out

def head_sink(tp, seat):
    corner = tp.across_flats / math.sqrt(3.0)
    return float(np.clip(seat.radius + seat.chamfer - corner, 0.0, seat.chamfer))

# ---------------------------------------------------------------- top-level skills
def acquire(r: Runner, name, want="any", tries=3):
    """_acquire with re-planning from the new state when a grasp slips or a topple leaves the part tilted."""
    if r.held == name and getattr(r, "inhand", None) is not None:   # resumed from a hover with the part in hand
        return r.grasp, r.inhand
    k = pushes = edge_attempt = 0; edge_yaw = 0.0
    while True:
        try: return _acquire(r, name, want, edge_yaw)
        except GraspSlip as e:
            r.log.append(str(e)); r.hold(6); k += 1
            if k >= tries: raise
            tp = r.W.part(name)
            if (want != "flat" and tp.shape == "nut" and tp.across_flats <= 0.024
                    and classify(r.W, name) == "on_edge" and edge_attempt < len(EDGE_NUT_GRASP_SWEEP)):
                edge_yaw = EDGE_NUT_GRASP_SWEEP[edge_attempt]; edge_attempt += 1
        except NoGrasp as e:
            r.log.append(str(e)); pushes += 1
            if pushes > r.W._opts.get("max_push", 2): raise
            p = r.W.part_pose(name)[0]
            push_over(r, name, dist=0.07 + 0.04 * (pushes - 1) + (0.04 if edge_pen(p[:2]) > 0 else 0.0))

def _acquire(r: Runner, name, want="any", edge_yaw=0.0):
    """Pick `name` from whatever start state. want: any | head_up | head_down (bolt in-hand orientation
    needed by the next placement). Handles topple / lay-down regrasps."""
    W = r.W; tp = W.part(name); st = classify(W, name)
    if tp.shape == "washer": return pick(r, name, washer_grasps(W, name))
    if tp.shape == "nut":
        if st == "on_edge" and want == "flat":
            for _ in range(3):
                (topple_nut if W._opts.get("topple") else tip_nut)(r, name)
                if classify(W, name) != "on_edge": break
            else: raise RuntimeError("topple failed")
        return pick(r, name, nut_grasps(W, name, edge_yaw))
    if want == "any": return pick(r, name, bolt_grasps(W, name, "mid"))
    if st == "standing" and want == "head_down": return pick(r, name, bolt_grasps(W, name, "top"))
    if st == "standing" and want == "head_up" and tp.length < 0.07 and W._opts.get("topple_bolt", True):
        try:
            topple_bolt(r, name); st = classify(W, name)
        except RuntimeError as e: r.log.append(str(e))
    if st in ("standing", "leaning", "head_up"):
        pick(r, name, bolt_grasps(W, name, "top" if st == "standing" else "mid"))
        lay_down_bolt(r, name); st = classify(W, name)
        if W._opts.get("replan_after_lay"): raise Replan(name)
        if st != "lying": raise RuntimeError(f"lay-down left bolt {st}")
    try: return pick(r, name, bolt_grasps(W, name, want))
    except RuntimeError as e:   # e.g. head against the fixture: pick it anywhere, lay it down in the open, retry
        if "no feasible grasp" not in str(e): raise
        if DEBUG: print("  no", want, "grasp: relocate first")
        pick(r, name, bolt_grasps(W, name, "mid")); lay_down_bolt(r, name, want)
        if W._opts.get("replan_after_lay"): raise Replan(name)
        return pick(r, name, bolt_grasps(W, name, want))

def to_tray(r: Runner, name):
    if r.W.part(name).shape == "bolt" and classify(r.W, name) == "standing" and r.W._opts.get("tray_stand", True):
        return to_tray_standing(r, name)
    acquire(r, name)
    W = r.W; seat = W.seats()["tray"]; tp = W.part(name)
    fy = np.array([-math.sin(seat.yaw), math.cos(seat.yaw), 0.])
    k, n = W._opts.get("tray_slot", (0, 1)); txy = np.asarray(seat.xy, float)
    if n > 1 and getattr(seat, "half", None):   # spread parts along the tray (stacked parts don't count as in it)
        txy = np.asarray(seat.world((0.0, 0.8 * (-seat.half[1] + (k + 0.5) * 2 * seat.half[1] / n))), float)[:2]
    targets = []
    if tp.shape == "bolt":   # along the tray's long side, any elevation (a tilted bolt falls along it)
        for sgn in (1, -1):
            for e in (0, 20, 40, 60, 75):
                ax = math.cos(math.radians(e)) * sgn * fy - math.sin(math.radians(e)) * UP
                for e2 in (1, -1):
                    a2 = ax.copy(); a2[2] *= e2
                    for lz in (0.012, 0.03, 0.05):
                        targets.append(bolt_pose_axis(tp, txy, a2, seat.floor_z + lz))
    else:
        p, R = r.palm(); Rw = (T(p, R) @ r.inhand)[:3, :3]
        h = 0.5 * (tp.outer_diameter or tp.across_flats) + 0.03
        targets = [T(np.array([txy[0], txy[1], seat.floor_z + h]), yaw_R(j * math.pi / 4) @ Rw) for j in range(8)]
    if tp.shape == "bolt":
        low = [t for t in targets if abs(t[2, 0]) < 0.35]
        try: return place_pose(r, name, low, above=0.05, roll=0)
        except RuntimeError as e: r.log.append(str(e))
    place_pose(r, name, targets, above=0.05, roll=0 if tp.shape == "bolt" else None)

# ---------------------------------------------------------------- standing bolts (head down)
BLOCK_CLEAR_Z = 0.15        # held part's lowest point above this clears the fixture block (115 mm) when carried

def held_pose(r: Runner, q):
    p, R = r.P.fk(q); return T(p, R) @ r.inhand

def held_low(r: Runner, name, q):
    """Lowest world z of the held part when the arm is at q (modelled in-hand pose)."""
    Tw = held_pose(r, q); tp = r.W.part(name); ax = Tw[:3, 0]
    if tp.shape != "bolt": return Tw[2, 3] - 0.5 * (tp.outer_diameter or tp.across_flats)
    rad = 0.5 * tp.across_flats * math.sqrt(max(0.0, 1 - ax[2] ** 2))
    ends = [Tw[:3, 3] + ax * (tp.head_local_x + 0.5 * tp.head_height), Tw[:3, 3] + ax * tp.tip_x]
    return min(e[2] for e in ends) - rad

def held_hits(r: Runner, name, q, tol=0.001):
    """Contacts of the held part (moved with the palm) with anything but the robot."""
    P, env = r.P, r.env; Tw = held_pose(r, q)
    adr = env.part_qpos[name]; quat = np.zeros(4); mujoco.mju_mat2Quat(quat, Tw[:3, :3].flatten())
    P.d.qpos[:6] = q; P.d.qpos[adr:adr + 3] = Tw[:3, 3]; P.d.qpos[adr + 3:adr + 7] = quat
    mujoco.mj_forward(P.m, P.d)
    gp = env._geom_part; out = []
    for c in P.d.contact[:P.d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if gp.get(g1) == name: other = g2
        elif gp.get(g2) == name: other = g1
        else: continue
        if P.robot[other] or gp.get(other) == name: continue
        if c.dist < -tol: out.append(P.m.geom(other).name or gp.get(other))
    return out

def carry_free(r: Runner, name, qa, qb, step=0.06):
    r.P.sync(); n = max(1, int(np.ceil(np.abs(qb - qa).max() / step)))
    for t in np.linspace(0, 1, n + 1)[1:]:
        q = qa + t * (qb - qa)
        if r.P.collides(q, (name,), name) or held_hits(r, name, q): return False
    return True

def carry_to(r: Runner, name, pp, Rp, ref=None):
    """Move the held part to palm pose (pp, Rp): direct joint move when the robot and the held part stay
    clear of everything, else lift so the part clears the block, traverse, and come down vertically."""
    qa = r.solve(pp, Rp, allow=(name,), held=name, ref=ref)
    if carry_free(r, name, r.q, qa): r.move(qa); return
    pc, Rc = r.palm()
    hz = max(pc[2] + max(0.0, BLOCK_CLEAR_Z - held_low(r, name, r.q)),
             pp[2] + max(0.0, BLOCK_CLEAR_Z - held_low(r, name, qa)))
    if DEBUG: print(f"  carry via z {hz:.3f} (palm {pc[2]:.3f} -> {pp[2]:.3f})")
    r.line(np.array([pc[0], pc[1], hz]), Rc, allow=(name,))
    qh = r.solve(np.array([pp[0], pp[1], hz]), Rp, allow=(name,), held=name, ref=qa)
    r.move(qh)
    r.line(pp, Rp, allow=(name,))

def standing_targets(tp, xy, floor_z, rise, nyaw=12):
    """Bolt on its head, shank up, head underside `rise` above floor_z, over xy."""
    Rx = np.array([[0, 0, 1.], [0, 1, 0], [-1, 0, 0]]); out = []
    for k in range(nyaw):
        R = yaw_R(2 * math.pi * k / nyaw) @ Rx
        pos = np.array([xy[0], xy[1], floor_z + rise]) - R[:, 0] * (tp.head_local_x + 0.5 * tp.head_height)
        out.append(T(pos, R))
    return out

@contact_capped
def place_standing(r: Runner, name, targets, above=0.05):
    """Carry the held bolt above the best target, re-estimate the in-hand pose, descend, release low."""
    best = None
    for i, Tt in enumerate(targets):
        Tpalm = Tt @ inv(r.inhand); pp, Rp = Tpalm[:3, 3], Tpalm[:3, :3]
        try:
            qf = r.solve(pp, Rp, allow=(name,), held=name)
            qa = r.solve(pp + UP * above, Rp, allow=(name,), held=name, ref=qf)
        except RuntimeError as e:
            r.log.append(f"place {name}: {e}"); continue
        if held_hits(r, name, qf, tol=0.002): r.log.append(f"place {name}: held part hits"); continue
        cost = np.abs(qa - r.q).max() + np.abs(qf - qa).max()
        if best is None or cost < best[0] - 1e-3: best = (cost, i, pp, Rp, qa)
    if best is None: raise RuntimeError(f"place_standing {name}: infeasible; " + " | ".join(r.log[-2:])[:300])
    _, i, pp, Rp, qa = best
    carry_to(r, name, pp + UP * above, Rp, ref=qa)
    r.settle(nmax=10)
    p, R = r.W.part_pose(name); pc, Rc = r.palm()
    r.inhand = inv(T(pc, Rc)) @ T(p, R)          # re-estimate (heavy bolts slip/rotate in the pads)
    Tpalm = targets[i] @ inv(r.inhand); pp, Rp = Tpalm[:3, 3], Tpalm[:3, :3]
    if DEBUG: print(f"  place_standing step {r.steps} palm target {np.round(pp,3)} part axis {np.round(R[:,0],2)}")
    r.line(pp + UP * above, Rp, allow=(name,))
    checkpoint(r, name)
    r.line(pp, Rp, allow=(name,), vmax=r.W._opts.get("descend", 1.0) * VMAX)
    release(r, name, r.W._opts.get("release_back", 0.08))

def stand_grasps(W, name):
    """Vertical top-down grasps on the shank of a bolt standing on its head."""
    tp = W.part(name); p, R = W.part_pose(name); ah = R[:, 0]
    d = W._opts.get("stand_g", 0.016)
    g = p + ah * (tp.tip_x + min(d, 0.5 * (tp.under_head_x - tp.tip_x)))
    out = []
    for k in range(8):
        gr = Grasp(g, down_frame(yaw_R(k * math.pi / 8)[:, 0]), 0.5 * tp.diameter); out.append(gr)
    return out

@no_checkpoint
@contact_capped
def stand_up_on_table(r: Runner, name):
    """Lying bolt -> standing on its head on the table near where it lay (tilted tip grasp, rotate, put down)."""
    p0, _ = r.W.part_pose(name); f = r.W.fixture(); tp = r.W.part(name)
    if "betas" not in r.W._opts and tp.length < 0.07:   # short bolt: steeper grasp keeps the wrist off the table
        r.W._opts["betas"] = (60, 55, 65, 50)
        try: acquire(r, name, "head_down")
        except GraspSlip: raise
        except RuntimeError:
            r.W._opts.pop("betas"); acquire(r, name, "head_down")
        r.W._opts.pop("betas", None)
    else: acquire(r, name, "head_down")
    away = unit(np.array([p0[0] - f.x, p0[1] - f.y, 0.]))
    centre = r.palm(np.array(HUB_Q))[0][:2]; fxy = np.array([f.x, f.y])
    dirs = [away] + [yaw_R(math.radians(a)) @ away for a in (45, -45, 90, -90)]
    dirs.append(unit(np.array([*(centre - p0[:2]), 0.])))
    cands = [(edge_pen(p0[:2]), p0[:2])]
    for off in (0.04, 0.08, 0.12):
        for d in dirs:
            xy = p0[:2] + d[:2] * off
            if np.hypot(*(xy - fxy)) < 0.12: continue
            cands.append((0.5 * off + edge_pen(xy), xy))
    cands.sort(key=lambda c: c[0])
    hz = tp.head_local_x + 0.5 * tp.head_height    # standing: axis point at the table plane maps to the tip at hz - tip_x
    gz = hz - tp.tip_x - min(r.W._opts.get("stand_g", 0.016), 0.5 * (tp.under_head_x - tp.tip_x))
    def regrasp_ok(xy):   # the vertical regrasp at this spot must exist (safety box, J1/J3, fixture)
        for k in range(8):
            gr = Grasp(np.array([xy[0], xy[1], gz]), down_frame(yaw_R(k * math.pi / 8)[:, 0]), 0.5 * tp.diameter)
            try:
                q = r.solve(gr.palm, gr.R, allow=(name,)); r.solve(gr.palm + UP * 0.08, gr.R, ref=q, allow=(name,))
                return True
            except RuntimeError: continue
        return False
    err = RuntimeError("stand_up_on_table: no spot")
    for _, xy in cands[:10]:
        if not regrasp_ok(xy): continue
        try:
            place_standing(r, name, standing_targets(tp, xy, 0.0, r.W._opts.get("table_rise", 0.004), 24), above=0.04)
            break
        except RuntimeError as e:
            err = e
    else: raise err
    pl, Rl = r.palm()   # clear the standing bolt before the joint move to the top grasp
    pb, Rb = r.W.part_pose(name); top = (pb + Rb[:, 0] * tp.tip_x)[2]
    r.line(np.array([pl[0], pl[1], max(pl[2], top + 0.19)]), Rl, allow=(name,))   # open pad tips reach ~0.135 below the palm
    wait_rest(r, name)

def wait_rest(r: Runner, name, nmax=30, tol=0.0005):
    """Hold until the perceived part pose stops changing (per step)."""
    p, R = r.W.part_pose(name)
    for _ in range(nmax):
        r.hold(1); pn, Rn = r.W.part_pose(name)
        if np.linalg.norm(pn - p) < tol and np.linalg.norm(Rn - R) < 0.01: break
        p, R = pn, Rn

def to_tray_standing(r: Runner, name):
    W = r.W; tp = W.part(name)
    for attempt in range(3):
        st = classify(W, name)
        if st != "standing":
            if st != "lying":   # head up / leaning: lay it down first
                try: pick(r, name, bolt_grasps(W, name, "mid"))
                except NoGrasp as e:   # leaning on / boxed in by another part: knock it over into the open
                    r.log.append(str(e)); push_over(r, name, dist=0.07 + 0.04 * attempt); wait_rest(r, name); continue
                lay_down_bolt(r, name)
            stand_up_on_table(r, name)
            if classify(W, name) != "standing": continue
        try:
            pick(r, name, stand_grasps(W, name))
        except GraspSlip as e:
            r.log.append(str(e)); wait_rest(r, name); continue
        except NoGrasp as e:   # boxed in by other parts: knock it over into the open, stand it up again
            r.log.append(str(e)); push_over(r, name, dist=0.07 + 0.04 * attempt); wait_rest(r, name); continue
        if r.inhand[2, 0] < math.cos(math.radians(25)):   # held well off the approach axis: put it down, retry
            if DEBUG: print(f"  stand grasp tilted {np.round(r.inhand[:3,0],2)}: laying down")
            lay_down_bolt(r, name); wait_rest(r, name); continue
        break
    else: raise RuntimeError("to_tray_standing: could not get a standing grasp")
    seat = W.seats()["tray"]
    place_standing(r, name, standing_targets(tp, seat.xy, seat.floor_z, W._opts.get("tray_rise", 0.005)))

def to_hole(r: Runner, name, seat_id, on=None):
    if r.W._opts.get("insert", True):
        for k in range(2):
            try: return _to_hole(r, name, seat_id, on)
            except GraspSlip as e:
                r.log.append(str(e)); r.hold(10)
                if k == 1: raise
    return _to_hole(r, name, seat_id, on)

def _to_hole(r: Runner, name, seat_id, on=None):
    acquire(r, name, "head_up")
    W = r.W; seat = W.seats()[seat_id]; tp = W.part(name)
    rest = seat.top_z + W.part(on).thickness if on else seat.top_z - head_sink(tp, seat)
    if W._opts.get("insert", True): return insert_bolt(r, name, seat, rest, on)
    for rise in W._opts.get("rises", (0.012, 0.02, 0.03, 0.045)):
        try:
            place_pose(r, name, seat_targets_bolt(W, name, seat, rest, True, rise), above=0.05); return
        except RuntimeError as e:
            err = e
    raise err

def put_down(r: Runner, name):
    """Lower the held part straight down onto the table where it is and let go."""
    p = r.W.part_pose(name)[0]; tp = r.W.part(name)
    h = 0.5 * (tp.thickness if tp.shape != "bolt" else tp.across_flats)
    pl, Rl = r.palm()
    r.line(pl - UP * max(0.0, p[2] - h - 0.003), Rl, allow=(name,), vmax=0.03)
    release(r, name, 0.06); _settle_part(r, name)

def to_hex(r: Runner, name, seat_id):
    acquire(r, name, "flat")
    for _ in range(r.W._opts.get("regrasp_tries", 2)):
        if math.degrees(math.acos(min(1.0, abs(r.inhand[2, 2])))) < r.W._opts.get("regrasp_tilt", 5.0): break
        if DEBUG: print(f"  nut tilted {math.degrees(math.acos(min(1.0, abs(r.inhand[2, 2])))):.1f} deg in hand: regrasp")
        put_down(r, name); acquire(r, name, "flat")
    W = r.W; seat = W.seats()[seat_id]; tp = W.part(name)
    yaw0 = seat.flat_normal_yaw - math.pi / 2 + math.pi / 6
    z = seat.top_z + 0.5 * tp.thickness + W._opts.get("nut_rise", 0.004)
    targets = [T(np.array([seat.xy[0], seat.xy[1], z]), yaw_R(yaw0 + k * math.pi / 3)) for k in range(6)]
    targets += [T(t[:3, 3], t[:3, :3] @ np.diag([1, -1, -1.])) for t in targets]   # either face down
    place_pose(r, name, targets, above=0.05, servo_xy=seat.xy if W._opts.get("nut_servo", NUT_SERVO) else None)
    for _ in range(W._opts.get("nudges", 2)):
        wait_still(r, name)
        if not nut_perched(W, name, seat): break
        nudge_into_pocket(r, name, seat)

def wait_still(r: Runner, name, nmax=16):
    W = r.W; prev = W.part_pose(name); calm = 0
    for _ in range(nmax):
        r.hold(1); cur = W.part_pose(name)
        moving = np.linalg.norm(cur[0] - prev[0]) > 3e-4 or abs(cur[1][:, 2] @ prev[1][:, 2]) < math.cos(math.radians(0.5))
        calm = 0 if moving else calm + 1; prev = cur
        if calm >= 2: break

def nut_perched(W, name, seat):
    """Nut resting on the pocket rim/chamfer instead of its floor: tilted or high (perceived pose)."""
    tp = W.part(name); p, R = W.part_pose(name)
    tilt = math.degrees(math.acos(min(1.0, abs(R[2, 2]))))
    high = p[2] - (seat.floor_z + 0.5 * tp.thickness)
    if DEBUG: print(f"  perched? tilt {tilt:.1f} deg high {1000*high:.1f} mm")
    return tilt > W._opts.get("perch_deg", 6.0) or high > W._opts.get("perch_h", 0.0045)

def nudge_into_pocket(r: Runner, name, seat):
    """A nut perched on the pocket rim tilts toward the pocket centre: push its high side that way with the
    closed pads, their tips just above the fixture's top face."""
    W = r.W; o = W._opts; tp = W.part(name); p, R = W.part_pose(name)
    n = R[:, 2] if R[2, 2] > 0 else -R[:, 2]; d = n * [1, 1, 0]
    if np.linalg.norm(d) < 0.02: d = np.array([seat.xy[0] - p[0], seat.xy[1] - p[1], 0.])
    d = unit(d)
    ext = max(-(v @ d) for v in nut_vertices(tp) @ R.T)           # high side extent from the centre
    _, Zc = pad_for_gap(0.0); face = PAD_HALF[1] + 0.0036
    Rg = down_frame(d); z = seat.top_z + o.get("nudge_tip", 0.003) + Zc + PAD_HALF[2]
    start = p - d * (ext + face + 0.004); start[2] = z
    end = start + d * (0.004 + o.get("nudge_d", 0.006))
    r.grip = 0.0
    r.goto(start + UP * 0.04, Rg, via_z=0.3)
    r.line(start, Rg, allow=(name,))
    r.line(end, Rg, allow=(name,), vmax=0.02)
    r.line(end + UP * 0.05, Rg, allow=(name,))
    if DEBUG: print(f"  nudge step {r.steps} dir {np.round(d,2)} ext {1000*ext:.1f}")

def washer_over_hole(r: Runner, name, seat_id):
    acquire(r, name)
    seat = r.W.seats()[seat_id]; tp = r.W.part(name)
    p, R = r.palm(); Rw = (T(p, R) @ r.inhand)[:3, :3]
    for k, rise in enumerate(r.W._opts.get("washer_rises", (0.003, 0.006, 0.010))):
        z = seat.top_z + 0.5 * tp.thickness + rise
        targets = [T(np.array([seat.xy[0], seat.xy[1], z]), yaw_R(k * math.pi / 6) @ Rw) for k in range(12)]
        try: return place_pose(r, name, targets, above=0.04)
        except RuntimeError:
            if k == 2: raise

def _settle_part(r: Runner, name, nmax=16, tol=0.0003):
    """Hold until the perceived part pose stops moving (in-hand swing has died out)."""
    r.settle(nmax=10); prev = r.W.part_pose(name)[0]
    for _ in range(nmax):
        r.hold(1); cur = r.W.part_pose(name)[0]
        if np.linalg.norm(cur - prev) < tol: break
        prev = cur

def washer_on_bolt(r: Runner, name, bolt):
    """Lift above the bolt tip, travel at a safe height, settle and re-estimate the in-hand pose at a hover
    over the tip, servo the washer centre onto the bolt axis, then sleeve it in small probing descents;
    blocked descents (perceived washer stops following the palm) trigger a spiral search."""
    W = r.W; tp = W.part(name); bp, bR = W.part_pose(bolt); btp = W.part(bolt)
    tip = bp + bR[:, 0] * btp.tip_x; ax = unit(-bR[:, 0])           # shank direction, tip end up
    if classify(W, bolt) == "standing" and W._opts.get("stand_prior", True):
        # a bolt standing on its head on the table is vertical with its tip at a known height: only the
        # perceived xy is used (rotation and z errors removed)
        ax = UP.copy(); tip = np.array([bp[0], bp[1], btp.head_local_x + 0.5 * btp.head_height - btp.tip_x])
    half = 0.5 * tp.thickness; o = W._opts
    hover = o.get("washer_hover", 0.012)                            # washer underside above the tip
    wp0 = W.part_pose(name)[0]
    held = r.held == name and getattr(r, "inhand", None) is not None   # resumed at the hover with the washer in hand
    # pick with a lift that already clears the bolt tip
    lift = max(0.10, tip[2] + hover + half + 0.03 - wp0[2])
    for k in range(0 if held else 3):
        try:
            gr, _ = pick(r, name, washer_grasps(W, name), lift=lift)
            wpk = W.part_pose(name)[0]; off = gr.R.T @ (np.array([wpk[0], wpk[1], half]) - gr.palm)
            if abs(off[1]) > o.get("washer_pinch", 0.008):   # one pad dropped into the hole (ring-wall pinch):
                pl, Rl = r.palm(); r.line(pl - UP * (pl[2] - gr.palm[2] - 0.004), Rl, allow=(name,))   # the shank would hit it
                r.grip = 1.0; r.hold(4); r.line(pl, Rl, allow=(name,)); _settle_part(r, name)
                raise GraspSlip(f"pick {name}: ring-wall pinch {1000 * off[1]:.0f} mm off centre")
            break
        except GraspSlip as e:
            r.log.append(str(e)); r.hold(6)
            if DEBUG: print(" ", e)
            if k == 2: raise
    if held: gr = r.grasp
    prior = W._opts.get("washer_prior", True)
    if prior and not held:   # in-hand centre: jaws centre it across the fingers (y=0); its height on the table is known
        wpk = W.part_pose(name)[0]
        tin = gr.R.T @ (np.array([wpk[0], wpk[1], half]) - gr.palm)
        if abs(tin[1]) < o.get("washer_ycap", 0.006): tin[1] = 0.0   # else a chord grip: keep the perceived offset
        r.inhand[:3, 3] = tin
    def axis_xy(z):   # bolt axis point at height z
        return tip[:2] + ax[:2] / max(ax[2], 0.5) * (z - tip[2])
    def palm_for(c, Rw):
        Tpalm = T(c, Rw) @ inv(r.inhand); return Tpalm[:3, 3], Tpalm[:3, :3]
    p, R = r.palm(); Rw = (T(p, R) @ r.inhand)[:3, :3]
    Rlev = rot_axis(np.cross(Rw[:, 2], UP), math.asin(min(1.0, np.linalg.norm(np.cross(Rw[:, 2], UP))))) @ Rw \
        if Rw[2, 2] > 0 else Rw
    zh = tip[2] + hover + half
    c = np.array([*axis_xy(zh), zh])
    if prior:   # keep the palm orientation: a perceived-tilt correction would swing the centre by
        Rp = r.palm()[1]; pp = c - Rp @ r.inhand[:3, 3]   # (rotation error) x (palm-washer lever ~0.1 m)
    else: pp, Rp = palm_for(c, Rlev)
    pl, Rl = r.palm()
    wv = o.get("washer_vmax", 0.025)   # a rim-held washer flies out of the pads when a fast move stops
    if pl[2] < pp[2]: r.line(np.array([pl[0], pl[1], pp[2]]), Rl, allow=(name,), vmax=wv)
    r.line(pp, Rp, allow=(name,), vmax=wv)
    _settle_part(r, name); check_held(r, name, tol=0.02)
    # settle, re-estimate the in-hand pose, re-centre (translation keeps the in-hand pose valid)
    for _ in range(o.get("washer_servo", 2)):
        _settle_part(r, name)
        wp, wR = W.part_pose(name); pc, Rc = r.palm()
        if prior:   # in-hand centre from the grasp model (swing about the jaw line keeps the centre)
            wp = (T(pc, Rc) @ r.inhand)[:3, 3]
        else: r.inhand = inv(T(pc, Rc)) @ T(wp, wR)
        err = np.array([*axis_xy(wp[2]), wp[2]]) - wp; err[2] = zh - wp[2]
        if DEBUG: print(f"  washer hover step {r.steps} err {np.round(err*1000,1)} mm tilt {math.degrees(math.acos(min(1,abs(wR[2,2])))):.1f}")
        if np.linalg.norm(err) < 0.0007: break
        r.line(pc + err, Rc, allow=(name, bolt), vmax=0.02)
    checkpoint(r, name)
    pc0, Rc = r.palm(); w0 = W.part_pose(name)[0]
    probe = o.get("washer_probe", 0.0025)       # descent below the tip used to test that the shank entered
    sleeve = o.get("washer_sleeve", 0.015)
    def state():
        r.settle(nmax=6); r.hold(2); return W.part_pose(name)
    def tilt_deg(a, b): return math.degrees(math.acos(np.clip(a[:, 2] @ b[:, 2], -1, 1)))
    vdown = o.get("washer_vdown", 0.02); tol_lag = o.get("washer_block", 0.0015)
    tol_tilt = o.get("washer_tilt_block", 2.0); nudge = o.get("washer_nudge", 0.002)
    up = hover; ok = False; off = np.zeros(2); tried = []; k_sp = 0
    for i in range(o.get("washer_tries", 14)):
        base = pc0 + np.array([off[0], off[1], 0.0]); tried.append(off.copy())
        if i: r.line(base - UP * (hover - up), Rc, allow=(name, bolt), vmax=0.02)
        wa, Ra = state() if i else (w0, W.part_pose(name)[1])
        r.line(base - UP * (hover + probe), Rc, allow=(name, bolt), vmax=vdown)
        wb, Rb = state()
        lag = (wb[2] - wa[2]) + (hover + probe - (hover - up if i else 0.0))
        tl = tilt_deg(Ra, Rb)
        bl = lag > tol_lag or tl > tol_tilt
        if DEBUG: print(f"  probe {i} step {r.steps} off {np.round(off*1000,1)} lag {1000*lag:.1f} tilt {tl:.1f} blocked {bl}")
        up = min(hover, probe + 0.003)        # contact found: retreat just above the tip between probes
        if not bl:
            r.line(base - UP * (hover + sleeve), Rc, allow=(name, bolt), vmax=0.03)
            wc, Rcw = state()
            lag2 = (wc[2] - wb[2]) + (sleeve - probe); tl2 = tilt_deg(Rb, Rcw)
            if DEBUG: print(f"  sleeve step {r.steps} lag {1000*lag2:.1f} tilt {tl2:.1f}")
            if lag2 < tol_lag + 0.001 and tl2 < tol_tilt + 1: ok = True; break
            r.line(base - UP * (hover - up), Rc, allow=(name, bolt), vmax=0.02); Rb = Ra
        while True:   # next unvisited point of a hex spiral (rings of 6k points)
            k_sp += 1; ring, j = 1, k_sp - 1
            while j >= 6 * ring: j -= 6 * ring; ring += 1
            a = 2 * math.pi * j / (6 * ring) + 0.4 * ring
            cand = ring * o.get("washer_spiral", 0.0022) * np.array([math.cos(a), math.sin(a)])
            if min(np.linalg.norm(cand - t) for t in tried) > 0.001 or k_sp > 40: break
        off = cand
    if not ok: raise RuntimeError("washer_on_bolt: search failed")
    if o.get("washer_low", WASHER_LOW) and classify(W, bolt) == "standing":
        # Let go 15 mm up the shank, the washer falls ~8 cm and lands anywhere in its 2 mm play (ideal band
        # 0.6 mm). Carry it down the shank instead, centre it on the axis, set it on the bearing face (the real
        # washer rode ~1 mm higher in the pads than modelled), slacken the pads so it settles onto the face
        # still touching them, then let go: the engine's hold scores its first sample, a falling washer there.
        zt = btp.head_height + half + o.get("washer_drop", 0.0)
        pc, Rc = r.palm(); wc = (T(pc, Rc) @ r.inhand)[:3, 3]
        r.line(pc + np.r_[axis_xy(zt) - wc[:2], zt - wc[2]], Rc, allow=(name, bolt), vmax=o.get("washer_vlow", 0.03))
        for _ in range(2):
            r.settle(nmax=10); wp = W.part_pose(name)[0]; d = axis_xy(wp[2]) - wp[:2]
            if DEBUG: print(f"  washer low step {r.steps} off {np.round(1000*d, 2)} mm z {1000*(wp[2]-zt):.1f} mm")
            if np.linalg.norm(d) < 0.0003 or np.linalg.norm(d) > 0.004: break
            pc, Rc = r.palm(); r.line(pc + np.r_[d, 0.0], Rc, allow=(name, bolt), vmax=0.02)
        ease = o.get("washer_ease", 0.0005)
        if ease > 0 and r.grasp is not None:   # pads slack, still touching: it slides down onto the face in contact
            r.hold(o.get("washer_ease_steps", 4), grip=pad_for_gap(r.grasp.hw + ease)[0])
    release(r, name, o.get("washer_back", 0.08))

def run_goal(r: Runner, goal):
    """One engine Goal -> skill."""
    W = r.W
    if W._opts.get("skip_met", True) and r.env._goal_ok(goal): return   # e.g. a washer already seated over its bore
    if not goal.seat: return washer_on_bolt(r, goal.part, goal.on)
    seat = W.seats()[goal.seat]; tp = W.part(goal.part)
    if seat.kind == "tray":
        return to_tray_standing(r, goal.part) if goal.pose == "standing" else to_tray(r, goal.part)
    if seat.kind == "hex_pocket": return to_hex(r, goal.part, goal.seat)
    if tp.shape == "washer": return washer_over_hole(r, goal.part, goal.seat)
    return to_hole(r, goal.part, goal.seat, goal.on or None)

def order_goals(goals):
    """Washers that something stacks on go first."""
    base = {g.on for g in goals if g.on}
    return sorted(goals, key=lambda g: 0 if g.part in base else 1)

def solve_episode(r: Runner):
    for g in order_goals(r.env.task.goals):
        if r.done: break
        for k in range(r.W._opts.get("goal_tries", 3)):
            try:
                run_goal(r, g); break
            except PartDropped as e:   # re-plan from the new state: open, back off, let the part settle
                r.log.append(str(e))
                if DEBUG: print(" ", e, "step", r.steps)
                r.held = None; r.hold(OPEN_STEPS, grip=1.0)
                pl, Rl = r.palm(); r.line(pl + UP * 0.08, Rl); r.hold(10)
                if k == r.W._opts.get("goal_tries", 3) - 1 or r.steps > 0.75 * r.max_steps: raise
    while not r.done and r.steps < r.max_steps:   # wait for settle/success
        r.hold(1, grip=1.0)
        if r.steps > 0 and r.res is not None and r.res.success: break
