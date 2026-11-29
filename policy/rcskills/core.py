"""Shared harness: env construction (custom tasks, fixture-pose override), noisy 'perceived' world,
IK + collision planner on a copy of the engine model, and step-budgeted joint-delta execution."""
from __future__ import annotations
import json, math, os, sys
from pathlib import Path
import numpy as np, mujoco



os.environ.setdefault("MUJOCO_GL", "egl")
from ..twin.rc_twin.tasks import tabletop as TT, variation as VAR
from ..twin.rc_twin.tasks.tabletop import TabletopEnv, TableTask
from ..twin.rc_twin.tasks.fixture import FixturePose, seats_for, FIXTURE_SPEC, FIXTURE_ORIGIN, NOMINAL_YAW
from ..twin.rc_twin.schema import JointDelta
from ..twin.rc_twin.arm_limits import SAFETY_PLANES, BOX_BODIES, J1_RANGE, J3_RANGE, JOINT_STEP_CLAMP

VMAX = 0.0495          # rad per step, under the 0.05 clamp
IK_STRICT = os.environ.get("RC_IK_STRICT", "1") == "1"   # reject IK "solutions" rotated 180 deg from the target (zero error there)
FIX_CLEAR = float(os.environ.get("RC_FIX_CLEAR", "0.0"))   # planner clearance (m) kept from fixture geoms: covers perceived-pose error
FLANGE_STEP = 0.05     # m per 50 ms step: path cap only; the speed governor below is what keeps tool0 under the stop
FLANGE_RAMP = 0.05     # m/step^2: per-step flange displacement growth cap (soft start)
FLANGE_STEP_LOW = 0.020  # near the table contacts jolt the flange: 0.40 m/s while the palm is below LOW_Z
LOW_Z = 0.12
SPEED_LIMIT = 0.50     # m/s: predicted flange (tool0) speed ceiling; the protective stop is at 0.6
GOVERN = True          # predict every step on a copy of the live physics and scale it to stay under SPEED_LIMIT
TRACK_TOL = 0.05       # rad of servo tracking error tolerated before the target is pulled back
BOX_MARGIN = 0.01      # m kept inside the safety box by every UR joint origin
JOINT_MARGIN = 0.03    # rad kept inside the J1 / J3 ranges
HUB_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)   # HOME_Q: safe detour pose
PAD_HALF = np.array([0.0135, 0.0038, 0.0325])   # pad box half sizes (gripper x, y, z)
# measured: gripper cmd -> pad centre |y| and depth z along approach, in the gripperframe (palm) site
PAD_G = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0])
PAD_Y = np.array([0.0036, 0.0037, 0.0092, 0.0171, 0.0249, 0.0402, 0.0545, 0.0675])
PAD_Z = np.array([0.1056, 0.1056, 0.1054, 0.1046, 0.1031, 0.0984, 0.0912, 0.0819])

def pad_for_gap(half_gap):
    """Command, pad-centre depth for an inner half gap (pad face to centre line)."""
    cy = half_gap + PAD_HALF[1]
    return float(np.interp(cy, PAD_Y, PAD_G)), float(np.interp(cy, PAD_Y, PAD_Z))

# ------------------------------------------------------------------ env
_FIX_OVERRIDE = {"pose": None}
_orig_draw_fixture = VAR.draw_fixture
def _draw_fixture(ep, profile, shapes, clear_of, tries=60):
    if _FIX_OVERRIDE["pose"] is None:
        return _orig_draw_fixture(ep, profile, shapes, clear_of, tries)
    dx, dy, dyaw = _FIX_OVERRIDE["pose"]
    ep.fixture = FixturePose(FIXTURE_ORIGIN[0] + dx, FIXTURE_ORIGIN[1] + dy, NOMINAL_YAW + math.radians(dyaw))
    _FIX_OVERRIDE["clear"] = bool(clear_of(ep.fixture, shapes))
VAR.draw_fixture = _draw_fixture

PACKS = Path(__file__).resolve().parents[1] / "packs"
_ENVS: dict = {}
def make_env(task: str) -> TabletopEnv:
    """Public task id, or a JSON file name in packs/ (single tabletop task)."""
    if task not in _ENVS:
        p = PACKS / f"{task}.json"
        if p.exists():
            env = TabletopEnv(TableTask.from_json(json.loads(p.read_text()), default_visibility="public"))
        else:
            env = TabletopEnv(task)
        env.render = False
        _ENVS[task] = env
    return _ENVS[task]

def reset(env, seed, fixture=None):
    """fixture: None (public draw) or (dx m, dy m, dyaw deg) about nominal. Returns (obs, clear)."""
    _FIX_OVERRIDE["pose"] = fixture; _FIX_OVERRIDE["clear"] = True
    obs = env.reset(seed)
    _FIX_OVERRIDE["pose"] = None
    return obs, _FIX_OVERRIDE["clear"]

def rot_axis(axis, ang):
    axis = np.asarray(axis, float); axis = axis / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(ang) * K + (1 - math.cos(ang)) * K @ K

def rand_rot(rng, deg):
    v = rng.normal(size=3); return rot_axis(v, math.radians(deg))

class World:
    """What a perception stack would report: true poses plus a fixed per-object error."""
    def __init__(self, env, pos_err=0.0, rot_err_deg=0.0, seed=0):
        self.env = env; self.pe, self.re = pos_err, rot_err_deg
        self.rng = np.random.default_rng(10_000 + seed); self._bias = {}; self._opts = {}
    def _b(self, key):
        if key not in self._bias:
            d = self.rng.normal(size=3); d /= np.linalg.norm(d)
            if key == "fixture":  # planar pose: xy offset + yaw error
                d[2] = 0; d /= np.linalg.norm(d)
                self._bias[key] = (d * self.pe, math.radians(self.re) * self.rng.choice([-1, 1]))
            else:
                self._bias[key] = (d * self.pe, rand_rot(self.rng, self.re) if self.re else np.eye(3))
        return self._bias[key]
    def part_pose(self, name):
        p, R = self.env.part_pose(name); dp, dR = self._b(name)
        return p + dp, dR @ R
    def fixture(self):
        f = self.env.fixture_pose; dp, dy = self._b("fixture")
        return FixturePose(f.x + dp[0], f.y + dp[1], f.yaw + dy)
    def seats(self):
        return seats_for(self.env.task.fixture_spec or FIXTURE_SPEC, self.fixture())
    def part(self, name):
        return self.env._parts[name].part

# ------------------------------------------------------------------ planner
class Planner:
    def __init__(self, env):
        self.env, self.m = env, env.model
        self.fix_clear = FIX_CLEAR
        self.fixture_geoms = {g for g in range(self.m.ngeom) if (self.m.geom(g).name or "").startswith("fixture")}
        if self.fix_clear > 0:   # private model copy: the margin only widens the planner's contact search
            import copy
            self.m = copy.deepcopy(env.model)
            for g in self.fixture_geoms: self.m.geom_margin[g] = self.fix_clear
        self.d = mujoco.MjData(self.m); self.site = env.tip
        m = self.m; root = m.body_rootid[m.body("base_link").id]
        self.robot = np.array([m.body_rootid[m.geom_bodyid[g]] == root for g in range(m.ngeom)])
        self.pads = {m.geom("gripper/right_pad1").id, m.geom("gripper/left_pad1").id}
        self.lo, self.hi = env.ctrl_range[:6, 0], env.ctrl_range[:6, 1]
        self.table = m.geom("table").id if "table" in [m.geom(i).name for i in range(m.ngeom)] else -1
        self.box_bodies = np.array([m.body(b).id for b in BOX_BODIES]); self.base = m.body("base_link").id
        self.flange = m.body("tool0").id
    def safe(self, q, kin=True):
        """Inside the protective-stop limits (J1/J3 ranges, joint origins in the base-frame box), with margin."""
        if not J1_RANGE[0] + JOINT_MARGIN <= q[0] <= J1_RANGE[1] - JOINT_MARGIN:
            self.unsafe = f"J1={q[0]:.2f}"; return False
        if not J3_RANGE[0] + JOINT_MARGIN <= q[2] <= J3_RANGE[1] - JOINT_MARGIN:
            self.unsafe = f"J3={q[2]:.2f}"; return False
        if kin:
            self.d.qpos[:6] = q; mujoco.mj_kinematics(self.m, self.d)
        pts = self.d.xpos[self.box_bodies] - self.d.xpos[self.base]
        for name, (ax, b, sg) in SAFETY_PLANES.items():
            if float((sg * (pts[:, ax] - b)).min()) < BOX_MARGIN:
                self.unsafe = f"plane:{name}"; return False
        return True
    def path_safe(self, qa, qb, step=0.05):
        n = max(1, int(np.ceil(np.abs(qb - qa).max() / step)))
        return all(self.safe(qa + t * (qb - qa)) for t in np.linspace(0, 1, n + 1)[1:])
    def flange_pos(self, q):
        self.d.qpos[:6] = q; mujoco.mj_kinematics(self.m, self.d)
        return self.d.xpos[self.flange].copy()
    def sync(self):
        e = self.env.data
        self.d.qpos[:] = e.qpos; self.d.mocap_pos[:] = e.mocap_pos; self.d.mocap_quat[:] = e.mocap_quat
    def fk(self, q):
        self.d.qpos[:6] = q; mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.site].copy(), self.d.site_xmat[self.site].reshape(3, 3).copy()
    def ik(self, q0, pos, R, iters=300, tol=2e-4, rtol=2e-3):
        q = np.array(q0, float); jp = np.zeros((3, self.m.nv)); jr = np.zeros((3, self.m.nv))
        for _ in range(iters):
            p, Rc = self.fk(q)
            ep = pos - p
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            if np.linalg.norm(ep) < tol and np.linalg.norm(er) < rtol:
                # er (sum of axis cross products) is zero for ANY 180 deg rotation as well: a "converged" pose can be
                # flipped about some axis (seen: palm yawed 180 deg and tilted 14 deg at a washer grasp)
                if not IK_STRICT or np.trace(Rc.T @ R) > 2.99: return q, True
                if np.trace(Rc.T @ R) < 0: return q, False   # stuck at the flip: no gradient, let another seed try
            mujoco.mj_comPos(self.m, self.d); mujoco.mj_jacSite(self.m, self.d, jp, jr, self.site)
            J = np.vstack([jp[:, :6], jr[:, :6]]); e = np.concatenate([ep, er])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo, self.hi)
        return q, False
    def contacts(self, q, allow=(), held=None, table_slack=0.003):
        """Robot (and held part) vs world penetrations at q. held: part name moved rigidly with the palm."""
        self.d.qpos[:6] = q
        mujoco.mj_forward(self.m, self.d)
        bad = []
        gp = self.env._geom_part
        for c in self.d.contact[:self.d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            r1, r2 = self.robot[g1], self.robot[g2]
            if r1 == r2: continue
            other = g2 if r1 else g1; mine = g1 if r1 else g2
            op = gp.get(other)
            if op is not None and (op in allow or op == held): continue
            if other == self.table and c.dist > -table_slack: continue
            lim = self.fix_clear - 0.0005 if other in self.fixture_geoms else -0.0005
            if c.dist < lim: bad.append((self.m.geom(mine).name, self.m.geom(other).name or op))
        return bad
    def collides(self, q, allow=(), held=None):
        if not self.safe(q):
            return True
        return bool(self.contacts(q, allow, held))
    def path_free(self, qa, qb, allow=(), held=None, step=0.08):
        n = max(1, int(np.ceil(np.abs(qb - qa).max() / step)))
        return all(not self.collides(qa + t * (qb - qa), allow, held) for t in np.linspace(0, 1, n + 1)[1:])

# a few arm configurations that cover the work area on different wrist branches
SEEDS = [np.array(s) for s in (
    (-2.93, -1.28, -2.08, -1.37, 1.57, 0.62),     # home
    (-2.60, -1.90, -1.90, -0.90, 1.57, 0.0),      # elbow up, wrist down, reaching +y
    (-3.30, -1.90, -1.90, -0.90, 1.57, 0.0),      # reaching -y
    (-2.93, -2.00, -1.60, -1.10, 1.57, 1.57),
    (-2.30, -1.60, -2.20, -0.90, 1.57, 0.0),
    (-3.60, -1.60, -2.20, -0.90, 1.57, 0.0),
    (-2.93, -1.50, -1.80, -3.40, -1.57, 0.0),     # wrist flipped
    (-2.93, -1.20, -2.40, 0.30, 1.57, 0.0),
)]  # all inside the J1 (HOME +-90 deg) / J3 [-160, -30] deg protective-stop ranges

class Runner:
    def __init__(self, env, world, max_steps=1200):
        self.env, self.W = env, world; self.P = Planner(env); self.steps = 0
        self.grip = 1.0; self.res = None; self.max_steps = max_steps; self.log = []
        self.held = None
        self._sd = mujoco.MjData(env.model); self._v6 = np.zeros(6)
        self.flange_id = env.model.body("tool0").id; self.vpred = 0.0; self.governed = 0; self._fprev = 0.0
    @property
    def q(self): return self.env.target.copy()
    def _speed(self, d):
        mujoco.mj_objectVelocity(self.env.model, d, mujoco.mjtObj.mjOBJ_BODY, self.flange_id, self._v6, 0)
        return float(np.linalg.norm(self._v6[3:]))
    def predict(self, dq, hold=1):
        """Peak flange speed over this step and `hold` zero steps after it, simulated on a copy of the live
        physics with the engine's own servo (lookahead filter + velocity feed-forward)."""
        env, d = self.env, self._sd
        mujoco.mj_copyData(d, env.model, env.data)
        lo, hi = env.ctrl_range[:6, 0], env.ctrl_range[:6, 1]
        tgt, qc = env.target.copy(), env.q_cmd.copy()
        g = env.grip_closed_ctrl + self.grip * (env.grip_open_ctrl - env.grip_closed_ctrl)
        d.ctrl[env.grip_act] = g
        alpha, ff = TT._LOOKAHEAD_ALPHA, TT._ARM_KV / TT._ARM_KP
        peak = 0.0
        for k in range(1 + hold):
            v = np.clip(dq, -JOINT_STEP_CLAMP, JOINT_STEP_CLAMP) if k == 0 else np.zeros(6)
            t1 = np.clip(tgt + v, lo, hi); qd = v / TT.CONTROL_DT
            for _ in range(TT.SUBSTEPS):
                qc += alpha * (t1 - qc)
                d.ctrl[:6] = np.clip(qc + ff * qd, lo, hi)
                mujoco.mj_step(env.model, d)
                peak = max(peak, self._speed(d))
            tgt = t1
        return peak
    @property
    def done(self):
        if getattr(self, "ignore_done", False): return self.steps >= self.max_steps   # twin: record past success
        return (self.res is not None and self.res.done) or self.steps >= self.max_steps
    def step(self, dq):
        if self.done: raise StopIteration("episode over")
        dq = np.asarray(dq, float)
        if not dq.any(): self._fprev = 0.0
        if GOVERN and self.W._opts.get("govern", True):
            lim = self.W._opts.get("speed_limit", SPEED_LIMIT); s = 1.0
            for _ in range(6):
                p = self.predict(s * dq)
                if p <= lim: break
                s = 0.0 if s < 0.05 else s * min(0.9, 0.97 * lim / p)
            else:
                s = 0.0
            if s < 1.0: self.governed += 1
            dq = s * dq; self.vpred = max(self.vpred, p)
        self.res = self.env.step(JointDelta(values=np.asarray(dq, float), gripper=float(self.grip)))
        self.steps += 1
    def move(self, qg, vmax=VMAX):
        """Joint-space move; detours via a hub when the straight joint path leaves the safety limits."""
        qg = np.asarray(qg, float)
        if not self.P.path_safe(self.q, qg):
            for hub in self.hubs():
                if self.P.path_safe(self.q, hub) and self.P.path_safe(hub, qg):
                    self._move(hub, vmax); break
        self._move(qg, vmax)
    def hubs(self):
        q = self.q
        return [np.array([q[0], -1.6, -1.8, q[3], q[4], q[5]]), np.array(HUB_Q), np.array([q[0], *HUB_Q[1:]])]
    def _move(self, qg, vmax=VMAX):
        qg = np.asarray(qg, float)
        guard = 0; last = self._fprev if self.W._opts.get("carry_ramp", True) else 0.0
        while True:
            e = self.env.data.qpos[:6] - self.q
            lag = self.env.data.qpos[:6] - (self.env.q_cmd if self.W._opts.get("track_cmd", True) else self.q)
            if np.abs(lag).max() > TRACK_TOL and guard < 20:
                guard += 1   # arm blocked or lagging: pull the target back so the servo cannot whip (speed stop)
                self.step(np.clip(0.6 * e, -vmax, vmax)); continue
            dq = qg - self.q
            if np.abs(dq).max() < 1e-6: break
            n = max(1, int(np.ceil(np.abs(dq).max() / vmax)))
            st = dq / n
            f0 = self.P.flange_pos(self.q); z0 = self.P.d.site_xpos[self.P.site][2]
            f1 = self.P.flange_pos(self.q + st); z1 = self.P.d.site_xpos[self.P.site][2]
            o = self.W._opts
            df = np.linalg.norm(f1 - f0)
            cap = o.get("fstep_low", FLANGE_STEP_LOW) if min(z0, z1) < LOW_Z else o.get("fstep", FLANGE_STEP)
            cap = min(cap, last + o.get("framp", FLANGE_RAMP))
            if df > cap:
                st = st * (cap / df); df = cap
            last = df
            self.step(st); self._fprev = df
    def hold(self, n, grip=None):
        if grip is not None: self.grip = grip
        for _ in range(n): self.step(np.zeros(6))
    def settle(self, tol=0.004, nmax=8):
        for _ in range(nmax):
            if np.abs(self.env.data.qpos[:6] - self.q).max() < tol: break
            self.step(np.zeros(6))
    def palm(self, q=None):
        return self.P.fk(self.q if q is None else q)
    def solve(self, pos, R, allow=(), held=None, seeds=(), check=True, ref=None):
        """IK for palm pose (pos, R), collision-free, closest to ref (default current q)."""
        self.P.sync(); ref = self.q if ref is None else ref
        best = None; why = []
        for s in (ref, *seeds, *SEEDS):
            q, ok = self.P.ik(s, pos, R)
            if not ok: why.append("ik"); continue
            if not self.P.safe(q): why.append(self.P.unsafe); continue
            if check:
                c = self.P.contacts(q, allow, held)
                if c: why.append(c[:2]); continue
            cost = np.abs(q - ref).max()
            if best is None or cost < best[1]: best = (q, cost)
            if cost < 0.3 and s is ref: break
        if best is None: raise RuntimeError(f"no IK {np.round(pos, 3)} {why[:4]}")
        return best[0]
    def goto(self, pos, R, allow=(), via_z=None, **kw):
        """Joint-space move to palm pose; if the straight joint path collides, go via a lifted waypoint."""
        qg = self.solve(pos, R, allow, self.held, **kw)
        self.P.sync()
        if not self.P.path_free(self.q, qg, allow, self.held) and via_z is not None:
            p0, R0 = self.palm()
            qv = self.solve(np.array([p0[0], p0[1], max(via_z, p0[2])]), R0, allow, self.held)
            self.move(qv)
        self.move(qg)
        return qg
    def line(self, pos, R, n=None, allow=(), vmax=VMAX):
        """Approximately straight palm path (IK at n intermediate points, interpolated orientation)."""
        p0, R0 = self.palm()
        if n is None: n = max(2, int(np.ceil(np.linalg.norm(pos - p0) / 0.02)))
        from scipy.spatial.transform import Rotation as Rot, Slerp
        sl = Slerp([0, 1], Rot.from_matrix([R0, R]))
        for t in np.linspace(0, 1, n + 1)[1:]:
            q = self.solve(p0 + t * (pos - p0), sl([t]).as_matrix()[0], allow, self.held, check=False)
            self.move(q, vmax)
