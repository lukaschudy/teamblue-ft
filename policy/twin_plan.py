"""Perceived digital twin: build a vendored-engine scene from perception, run rcskills in it, record actions."""
from __future__ import annotations
import math, os, time
import numpy as np, mujoco
from .rcskills import core, skills
from .twin.rc_twin.tasks.tabletop import TabletopEnv, TableTask, NOMINAL_POSE, KIT, START_POSES


def _quat(R):
    q = np.zeros(4); mujoco.mju_mat2Quat(q, np.asarray(R, float).reshape(9)); return q


def _frame(x, z_hint=(0, 0, 1)):
    x = np.asarray(x, float); x /= np.linalg.norm(x)
    z = np.asarray(z_hint, float); z = z - x * (z @ x)
    if np.linalg.norm(z) < 1e-6:
        z = np.array([1.0, 0, 0]) - x * x[0]
    z /= np.linalg.norm(z); y = np.cross(z, x)
    return np.column_stack([x, y, z])


def part_pose(h, fixture):
    """Initial 6D pose for a hypothesis h (kind, state, xy, dir, yaw); physics settles the rest."""
    part = KIT[h["kind"]]; xy = np.asarray(h["xy"], float)
    if part.shape == "bolt":
        d = np.r_[np.asarray(h["dir"], float), 0.0]
        if h["state"] == "lying":
            return np.r_[xy, part.across_flats / 2 + 0.002], _frame(d)
        if h["state"] == "standing":
            return np.r_[xy, part.length / 2 + 0.004], _frame([0, 0, -1.0], z_hint=(1, 0, 0))
        # leaning: head on the table at the far end, shank tilted ~55 deg up toward the fixture
        # head edge on the table: centre height = half the full length up the slope + the head's half width
        # (matches the engine: M30x100 at 60 deg -> 0.063 m). The old 55 deg / +0.012 m put the bolt ~1 cm into
        # the table, and the settle popped it upright, so every grasp was planned for a standing bolt.
        t = math.radians(60); Lf = part.length + part.head_height
        x = np.r_[-d[:2] * math.cos(t), -math.sin(t)]   # body +x points to the head (down, away from fixture)
        c = np.r_[xy, 0.5 * Lf * math.sin(t) + 0.5 * part.across_flats * math.cos(t) + 0.001]
        return c, _frame(x)
    if part.shape == "nut":
        if h["state"] == "on_edge":
            ax = np.r_[np.asarray(h["dir"], float)[::-1] * [-1, 1], 0.0]   # nut axis across the blob
            return _nut_edge(ax, part, xy)
        yaw = h.get("yaw", 0.0)
        return np.r_[xy, part.thickness / 2 + 0.001], _frame([math.cos(yaw), math.sin(yaw), 0.0])
    yaw = h.get("yaw", 0.0)
    return np.r_[xy, part.thickness / 2 + 0.001], _frame([math.cos(yaw), math.sin(yaw), 0.0])


def _nut_edge(ax, part, xy):
    z = ax / np.linalg.norm(ax); x = np.array([0, 0, -1.0]); y = np.cross(z, x)
    return np.r_[xy, part.across_flats * 0.577 + 0.003], np.column_stack([x, y, z])


SPOTS = ((0.62, -0.32), (0.84, -0.32), (0.70, -0.12), (0.92, -0.12))   # task-frame (pre LAYOUT_SHIFT) legal spawn spots; poses overridden


def _spawn_pose(h):
    """Engine start-pose label for a hypothesis: Goal validation needs it (a washer-on-bolt base must start standing)."""
    poses = START_POSES.get(KIT[h["kind"]].shape, ("lying",))
    return h["state"] if h.get("state") in poses else "lying"


def build_twin(hyps, goals, fixture, q, grip=1.0, settle_s=0.6):
    """hyps: list of dict(id, kind, state, xy, dir|yaw). goals: engine Goal dicts using hyp ids.
    fixture: (x, y, yaw rad). q: measured arm joints. Returns a reset TabletopEnv matching the estimate."""
    spec = {"task_id": "twin", "kind": "tabletop", "visibility": "public", "instruction": "twin",
            "description": "twin", "goals": goals,
            "parts": [{"id": h["id"], "part": h["kind"],
                       "spawn": {"xy": list(SPOTS[i]), "jitter": [0.01, 0.01], "yaw_deg": 0,
                                 "yaw_jitter_deg": 180, "pose": _spawn_pose(h)}} for i, h in enumerate(hyps)]}
    env = TabletopEnv(TableTask.from_json(spec, default_visibility="public")); env.render = False
    fx = (fixture[0] - NOMINAL_POSE.x, fixture[1] - NOMINAL_POSE.y, math.degrees(fixture[2] - NOMINAL_POSE.yaw))
    core.reset(env, 0, fixture=fx)
    m, d = env.model, env.data
    seats = core.World(env).seats()
    for h in hyps:
        b = env.part_body[h["id"]]; j = m.body_jntadr[b]; a = m.jnt_qposadr[j]; va = m.jnt_dofadr[j]
        if h.get("state") == "seated":   # already in its seat (a washer over a bore): spawn it there, no goal moves it
            s = seats[h["seat"]]; p, R = np.r_[s.xy, s.top_z + KIT[h["kind"]].thickness / 2 + 0.0005], np.eye(3)
        else:
            p, R = part_pose(h, fixture)
        d.qpos[a:a + 3] = p; d.qpos[a + 3:a + 7] = _quat(R); d.qvel[va:va + 6] = 0
    n = len(q)
    d.qpos[:n] = q; d.qvel[:n] = 0; d.ctrl[:n] = q
    env.q_cmd = np.array(q, float); env.target = np.array(q, float)
    mujoco.mj_forward(m, d)
    init = {}
    for h in hyps:
        b = env.part_body[h["id"]]; j = m.body_jntadr[b]
        init[h["id"]] = (m.jnt_qposadr[j], m.jnt_dofadr[j], d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 7].copy())
    for _ in range(int(settle_s / m.opt.timestep)):
        d.qpos[:n] = q; d.qvel[:n] = 0
        mujoco.mj_step(m, d)
    # a leaning bolt must stay leaning: if the settle moved it far from the perceived pose (popped upright or
    # fell flat), put it back and hold it there; planning on the wrong state gives grasps that miss
    for h in hyps:
        if h["state"] != "leaning":
            continue
        a, va, q0 = init[h["id"]]
        tilt = abs(d.xmat[env.part_body[h["id"]]].reshape(3, 3)[2, 0])
        if not (math.sin(math.radians(25)) < tilt < math.cos(math.radians(15))) or np.linalg.norm(d.qpos[a:a + 2] - q0[:2]) > 0.02:
            print(f"[twin] leaning {h['id']} settled to tilt-z {tilt:.2f}: restored", flush=True)
            d.qpos[a:a + 7] = q0; d.qvel[va:va + 6] = 0
    mujoco.mj_forward(m, d)
    return env


def imagine(env, max_steps, budget_s=40.0):
    """Run rcskills on the twin; returns recorded [(dq, grip)] and the twin outcome."""
    rec = []; step0 = env.step

    def step(a):
        if time.time() - t > budget_s:
            raise StopIteration("imagination budget")
        rec.append((np.asarray(a.values, float).copy(), float(a.gripper)))
        return step0(a)
    env.step = step
    t = time.time(); err = None
    W = core.World(env, 0.0, 0.0, 0); r = core.Runner(env, W, max_steps=max_steps)
    try:
        skills.solve_episode(r)
    except Exception as e:  # keep what was planned so far
        err = repr(e)
    env.step = step0
    res = r.res
    return rec, dict(success=bool(res and res.success), score=float(res.score) if res else 0.0,
                     steps=r.steps, err=err, wall=round(time.time() - t, 1), stop=env.protective_stop)


TRAY_SLOT = (0, 1)   # (index, count) of this tray goal among the episode's tray goals; spreads parts like the goal image
RETURN_Z = float(os.environ.get("RC_RETURN_Z", "0.40"))   # palm height before the joint-space return to the survey pose
REPLAN_LAY = os.environ.get("RC_REPLAN_LAY", "1") == "1"   # split rounds after a lay-down (real bolt may not lie as planned)
TWIN_VMAX = float(os.environ.get("RC_TWIN_VMAX", "0.50"))


def imagine_goal(env, return_q, max_steps, budget_s=20.0, push_first=(), checkpoint=False, held=None):
    """Closed-loop round: run the twin's single goal with rcskills, then lift and return to `return_q`
    (the wrist survey pose) so the real robot can re-look. Returns recorded [(dq, grip)] and the outcome."""
    rec = []; exp = []; step0 = env.step; t = time.time(); fid = env.model.body("tool0").id

    def step(a):
        if time.time() - t > budget_s:
            raise StopIteration("imagination budget")
        rec.append((np.asarray(a.values, float).copy(), float(a.gripper)))
        try:
            return step0(a)
        finally:   # twin arm state after this action: what the real proprio should read (lag guard)
            exp.append((env.data.qpos[:6].copy(), float(env.data.xpos[fid][2])))
    env.step = step
    W = core.World(env, 0.0, 0.0, 0); r = core.Runner(env, W, max_steps=max_steps); err = None
    W._opts["speed_limit"] = TWIN_VMAX   # real-arm speed runs up to ~35% above the twin's (contact, lag catch-up)
    W._opts["tray_slot"] = TRAY_SLOT
    W._opts["replan_after_lay"] = REPLAN_LAY; replan = None; cps = []

    cur = [None]; stopped = None

    def on_checkpoint(name):   # rec[:k] brings the real arm to the hover; rec[k:] descends and places
        pp, Rp = env.part_pose(name); pc, Rc = r.palm(); g = cur[0]
        cps.append(dict(part=name, k=len(rec), xyz=[float(v) for v in pp], axis=[float(v) for v in Rp[:, 0]],
                        normal=[float(v) for v in Rp[:, 2]], palm=[float(v) for v in pc],
                        goal=None if g is None else dict(part=g.part, seat=g.seat, on=g.on, pose=g.pose),
                        q_hover=[float(v) for v in r.q], Tp_pred=np.asarray(r.inhand).tolist()))
        if checkpoint and held is None:
            raise skills.Checkpoint(name)
    r.on_checkpoint = on_checkpoint
    if held is not None:
        _hold_part(env, r, held["part"], np.asarray(held["Tp"], float))
    try:
        if held is not None and held.get("tilted"):   # in-hand look says tilted: put it down, re-perceive, retry
            if env._parts[held["part"]].part.shape == "bolt":
                skills.lay_down_bolt(r, held["part"])
            raise skills.Replan(held["part"])
        for name in push_first:   # retry after an unexplained real miss: knock it over into a different state first
            try:
                skills.push_over(r, name)
            except Exception as e:
                r.log.append(f"push_first {name}: {e!r}")
        for g in skills.order_goals(env.task.goals):
            cur[0] = g; skills.run_goal(r, g)
        r.hold(6, grip=1.0)
    except skills.Checkpoint as e:   # stop recording at the hover: the caller looks, measures, then finishes
        stopped = cps[-1]
    except skills.Replan as e:   # bolt laid down for a regrasp: execute up to here, re-perceive, plan the rest
        pp, Rp = env.part_pose(e.name)
        replan = dict(name=e.name, xy=[float(v) for v in pp[:2]], axis=[float(v) for v in Rp[:, 0]],
                      k=len(rec), q=np.array(env.target, float))   # rec[:k] lays it down; q: the arm's target there
    except Exception as e:
        err = repr(e)
    goal_ok = bool(r.res and r.res.success); stop = env.protective_stop
    if stopped is not None:
        env.step = step0
        return rec, dict(success=False, steps=r.steps, err=None, wall=round(time.time() - t, 1), stop=stop, exp=exp,
                         replan=None, checkpoint=stopped, stopped=True, checkpoints=cps)
    if r.res is not None and r.res.done and not stop:
        r.res = None; r.ignore_done = True   # the twin episode ends on success; keep stepping so the return is recorded
    placed = {}
    try:
        placed = {g.part: [float(v) for v in env.part_pose(g.part)[0][:2]] for g in env.task.goals}
    except Exception:
        pass
    k_lift = lifted = None
    try:
        try:
            p, R = r.palm(); r.goto(np.r_[p[:2], max(p[2] + 0.12, RETURN_Z)], R)   # clear the fixture before the joint move
            k_lift, lifted = len(rec), robot_state(env)   # a chained next goal starts here, in this arm state (no return)
        except Exception:
            pass
        r.move(np.asarray(return_q, float)); r.hold(8, grip=1.0)
    except Exception as e:
        err = err or f"return: {e!r}"; print(f"[twin] return failed: {e!r}", flush=True)
    env.step = step0
    return rec, dict(success=goal_ok, steps=r.steps, err=err, wall=round(time.time() - t, 1), stop=stop, exp=exp,
                     replan=replan, checkpoint=cps[-1] if cps else None, checkpoints=cps,
                     k_lift=k_lift, lifted=lifted, placed=placed)


def robot_state(env):
    """The robot's full dynamic state (joints by name, actuator activations, the servo's target and lookahead
    command): a twin built for the next goal continues from it, so its plan starts where the arm really is,
    still settling, instead of at rest."""
    m, d = env.model, env.data
    joints = {m.joint(j).name: (float(d.qpos[m.jnt_qposadr[j]]), float(d.qvel[m.jnt_dofadr[j]]))
              for j in range(m.njnt) if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE}
    act = {m.actuator(a).name: float(d.act[m.actuator_actadr[a]]) for a in range(m.nu) if m.actuator_actadr[a] >= 0}
    return dict(joints=joints, act=act, target=np.array(env.target, float), q_cmd=np.array(env.q_cmd, float))


def set_robot_state(env, st):
    m, d = env.model, env.data
    for name, (qp, qv) in st["joints"].items():
        j = m.joint(name).id; d.qpos[m.jnt_qposadr[j]] = qp; d.qvel[m.jnt_dofadr[j]] = qv
    for name, a in st["act"].items():
        d.act[m.actuator_actadr[m.actuator(name).id]] = a
    env.target = np.array(st["target"], float); env.q_cmd = np.array(st["q_cmd"], float)
    mujoco.mj_forward(m, d)


def _hold_part(env, r, name, Tp, close_s=0.6, settle_s=0.3):
    """Twin starts with `name` held at palm-frame pose Tp: pin it there while the fingers close, then let it settle."""
    m, d = env.model, env.data; n = 6; q = d.qpos[:n].copy()
    pc, Rc = r.palm(); Tw = np.eye(4); Tw[:3, :3], Tw[:3, 3] = Rc, pc; Tw = Tw @ Tp
    b = env.part_body[name]; j = m.body_jntadr[b]; a = m.jnt_qposadr[j]; va = m.jnt_dofadr[j]
    d.ctrl[env.grip_act] = env.grip_closed_ctrl
    for i in range(int((close_s + settle_s) / m.opt.timestep)):
        d.qpos[:n] = q; d.qvel[:n] = 0
        if i * m.opt.timestep < close_s:
            d.qpos[a:a + 3] = Tw[:3, 3]; d.qpos[a + 3:a + 7] = _quat(Tw[:3, :3]); d.qvel[va:va + 6] = 0
        mujoco.mj_step(m, d)
    mujoco.mj_forward(m, d)
    pw, Rw = env.part_pose(name)
    T_in = np.eye(4); T_in[:3, :3] = Rc.T @ Rw; T_in[:3, 3] = Rc.T @ (pw - pc)
    r.held = name; r.inhand = T_in; r.grip = 0.0
    r.grasp = skills.Grasp(pw, Rc, 0.5 * float(getattr(env._parts[name].part, "diameter", 0.01) or 0.01))


def finish_from_hover(hyps, goals, fixture, q_hover, part, Tp_meas, return_q, max_steps, budget_s=20.0,
                      tilted=False):
    """Finish a goal from the pre-descent hover with a measured in-hand pose: the twin starts with the arm at
    q_hover and `part` held at Tp_meas (palm frame, r.inhand convention), runs only the descent/insert/release
    and the return to return_q. tilted: lay the part down instead (info["replan"] set) so the caller re-looks."""
    env = build_twin(hyps, goals, fixture, q_hover)
    return imagine_goal(env, return_q, max_steps, budget_s=budget_s, held=dict(part=part, Tp=Tp_meas, tilted=tilted))


def imagine_push(env, return_q, name, budget_s=8.0):
    """Record only a push-over of `name` (skills.push_over: sweep it along the table away from the fixture), then
    the return to `return_q`. For a part the twin cannot pick where it is (a leaning bolt jammed against a turned
    fixture): executing the push changes its state so the next round, after a fresh look, can pick it."""
    rec = []; exp = []; step0 = env.step; t = time.time(); fid = env.model.body("tool0").id; err = None

    def step(a):
        if time.time() - t > budget_s:
            raise StopIteration("imagination budget")
        rec.append((np.asarray(a.values, float).copy(), float(a.gripper)))
        try:
            return step0(a)
        finally:
            exp.append((env.data.qpos[:6].copy(), float(env.data.xpos[fid][2])))
    env.step = step
    W = core.World(env, 0.0, 0.0, 0); r = core.Runner(env, W, max_steps=10_000)
    # the real arm runs up to ~20% faster than the twin near contact (a push at the twin's 0.5 m/s hit 0.609 m/s,
    # over the 0.6 m/s protective stop): the whole push round runs slow
    W._opts["speed_limit"] = min(TWIN_VMAX, 0.30); W._opts["contact_vmax"] = 0.25; r.ignore_done = True
    try:
        skills.push_over(r, name)
        p, R = r.palm(); r.goto(np.r_[p[:2], max(p[2] + 0.12, RETURN_Z)], R)
        r.move(np.asarray(return_q, float)); r.hold(8, grip=1.0)
    except Exception as e:
        err = repr(e)
    env.step = step0
    return rec, dict(err=err, exp=exp)
