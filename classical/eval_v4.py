"""In-process harness: python classical/eval_v3.py run|calib TASK SEEDS [--entry policy.v4:ClassicalPolicyV4]
Runs the reference engine (contestant pack, package rc_engine) and the policy in one process."""
import argparse, importlib, json, math, os, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "rc_sdk")]
ENGINE = os.environ.get("RC_ENGINE_DIR", "/home/ubuntu/repos/rc_classical/pack/reality-check-practice/engine")
sys.path.insert(0, ENGINE)
os.environ.setdefault("MUJOCO_GL", "egl")
from rc_engine.tasks.tabletop import TabletopEnv, TableTask
from rc_engine.schema import encode_obs, JointDelta

def make(task):
    p = Path(task)
    if p.suffix == ".json" and p.exists():
        return TabletopEnv(TableTask.from_json(json.loads(p.read_text()), default_visibility="public"))
    return TabletopEnv(task)

def run(env, pol, seed, max_steps=1200):
    env.render = True
    raw = env.reset(seed); step = 0; res = None; act_t = 0.0; ep = f"ep{seed}"; imgs = raw.images
    wants = getattr(pol, "wants_image", lambda: True)  # harness speed-up only: skip renders the policy ignores
    while step < max_steps:
        if raw.images: imgs = raw.images
        else: raw.images = imgs
        obs = encode_obs(env.spec, step, raw, 90); obs["episode_id"] = ep
        t = time.time(); a = pol.act(obs); act_t += time.time() - t
        acts = a["actions"] if a["type"] == "action_chunk" else [a]
        for i, x in enumerate(acts):
            env.render = i == len(acts) - 1 and wants()
            res = env.step(JointDelta(values=np.asarray(x["values"], float), gripper=float(x["gripper"])))
            raw = res.obs; step += 1
            if res.done or step >= max_steps: break
        if res is not None and res.done: break
    return dict(seed=seed, success=bool(res and res.success), score=round(float(res.score), 1) if res else 0.0,
                steps=step, act_s=round(act_t, 1))

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("mode"); ap.add_argument("task"); ap.add_argument("seeds")
    ap.add_argument("--entry", default="policy.v4:ClassicalPolicyV4")
    a = ap.parse_args()
    s0, s1 = map(int, a.seeds.split(":"))
    mod, cls = a.entry.split(":"); pol = getattr(importlib.import_module(mod), cls)()
    os.environ.setdefault("RC_WEIGHTS_DIR", str(ROOT / "classical" / "weights"))
    (ROOT / "classical" / "weights").mkdir(exist_ok=True); (ROOT / "classical" / "weights" / "config.json").write_text("{}")
    pol.load(); env = make(a.task)
    for s in range(s0, s1):
        if a.mode == "run":
            r = run(env, pol, s); r["task"] = Path(a.task).stem; print(json.dumps(r), flush=True)
        else:  # calib: survey, then compare blobs with ground truth
            pol.calib = True; run(env, pol, s, max_steps=len(pol.survey) + 1)
            gt = []
            for tp in env.task.parts:
                p, R = env.part_pose(tp.name)
                gt.append(dict(name=tp.name, kind=tp.part.part_id, xy=np.round(p[:2], 4).tolist(), z=round(float(p[2]), 4),
                               x=np.round(R[:, 0], 2).tolist(), zax=np.round(R[:, 2], 2).tolist()))
            print(json.dumps(dict(task=Path(a.task).stem, seed=s, fixture=[env.fixture_pose.x, env.fixture_pose.y, env.fixture_pose.yaw],
                                  est=getattr(pol, "last_est", None), gt=gt)), flush=True)

if __name__ == "__main__":
    main()
