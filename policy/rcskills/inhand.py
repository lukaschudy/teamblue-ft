"""In-hand feedback from the wrist camera: is the part really grasped, and exactly where is it in the hand?

The wrist camera is rigid on tool0, so with the arm's measured joints the camera pose is exact (FK). After a pick,
the policy holds still at a check pose and calls:

    ok, why = grasp_check(model, data, part_body, img, opening, expect_open)   # gripper width + silhouette present
    Tin, info = estimate_inhand(model, data, part_body, img, Tin0)             # palm -> part transform

`estimate_inhand` is render-and-compare: the part is rendered (segmentation only, no lighting) at candidate in-hand
poses around the planner's assumed one (Tin0) with the twin's own model, and the pose whose silhouette best matches
the grey part pixels in the real wrist image wins (IoU inside a region around the fingers). Search: offset along the
pad width (palm x) and the approach (palm z), and tilt about the finger-closing axis (palm y), coarse then fine.

`data` must hold the arm at the measured joints and the gripper at its measured opening; the part's own qpos is
overwritten here. Frames as in rcskills: palm = gripperframe site; x = pad width, y = finger closing, z = approach.
"""
from __future__ import annotations

import math

import mujoco
import numpy as np

PALM_SITE = "gripperframe"
WRIST_CAM = "wrist"
GRIPPER_PREFIX = "gripper/"


def _T(p, R):
    M = np.eye(4); M[:3, :3] = R; M[:3, 3] = p; return M


def _rot(axis, ang):
    a = np.asarray(axis, float); a = a / np.linalg.norm(a); x, y, z = a; c, s, C = math.cos(ang), math.sin(ang), 1 - math.cos(ang)
    return np.array([[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                     [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                     [z * x * C - y * s, z * y * C + x * s, c + z * z * C]])


def grey_mask(img: np.ndarray) -> np.ndarray:
    """Grey PLA part pixels: low saturation, mid-to-bright value. Fingers are near-black, the table is brown
    wood and the fixture cyan, so this separates the held part well at the check pose (camera looking down)."""
    f = img.astype(np.float32) / 255.0
    mx, mn = f.max(-1), f.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-6)
    return (sat < 0.16) & (mx > 0.32)


class _Renderer:
    """Offscreen segmentation renders of the twin model, cached per model.

    A GL context must only be used on the thread that created it (a context from another thread deadlocks in
    CGLLockContext on macOS). So rendering happens on the caller's thread, and the policy (v4.py) runs all its
    planning on ONE long-lived worker thread (`policy_thread`) instead of the server's per-request threads."""
    _cache: dict = {}

    def __init__(self, model):
        import threading
        key = (id(model), threading.get_ident())
        r = self._cache.get(key)
        if r is None or r[0] is not model:
            if len(self._cache) > 6:
                for k in [k for k in list(self._cache)[:-3] if k[1] == threading.get_ident()]:
                    try: self._cache.pop(k)[1].close()
                    except Exception: pass
            rr = mujoco.Renderer(model, 360, 640); rr.enable_segmentation_rendering()
            self._cache[key] = r = (model, rr)
        self.r = r[1]

    def seg(self, data):
        self.r.update_scene(data, camera=WRIST_CAM)
        return self.r.render()[..., 0].copy()   # geom ids, -1 = background


import concurrent.futures as _cf
policy_thread = _cf.ThreadPoolExecutor(max_workers=1, thread_name_prefix="policy-gl")


def _geom_mask(seg, geoms):
    return np.isin(seg, geoms)


def _body_geoms(model, body_id):
    return np.array([g for g in range(model.ngeom) if model.geom_bodyid[g] == body_id], dtype=np.int32)


def _gripper_geoms(model):
    return np.array([g for g in range(model.ngeom)
                     if model.body(model.geom_bodyid[g]).name.startswith(GRIPPER_PREFIX)], dtype=np.int32)


def _set_part(model, data, part_body, Tw):
    j = model.body_jntadr[part_body]
    adr = model.jnt_qposadr[j]
    q = np.zeros(4); mujoco.mju_mat2Quat(q, Tw[:3, :3].flatten())
    data.qpos[adr:adr + 3] = Tw[:3, 3]; data.qpos[adr + 3:adr + 7] = q
    mujoco.mj_forward(model, data)


def _palm(model, data):
    s = model.site(PALM_SITE).id
    return _T(data.site_xpos[s].copy(), data.site_xmat[s].reshape(3, 3).copy())


def estimate_inhand(model, data, part_body: int, img: np.ndarray, Tin0: np.ndarray,
                    span=(0.012, 0.012, math.radians(20)), coarse=(5, 5, 7), fine=(5, 5, 5),
                    refine: bool | None = None) -> tuple[np.ndarray, dict]:
    """Palm->part transform best explaining the grey silhouette in the wrist image, searched around Tin0."""
    R = _Renderer(model)
    P = _palm(model, data)
    part_g, grip_g = _body_geoms(model, part_body), _gripper_geoms(model)
    obs_grey = grey_mask(img)

    def candidate(dx, dz, ty):
        """Shift the part by (dx, 0, dz) in the palm frame and tilt it about the palm y axis through its centre."""
        return _T(Tin0[:3, 3] + np.array([dx, 0.0, dz]), _rot((0, 1, 0), ty) @ Tin0[:3, :3])

    def masks(Tin):
        _set_part(model, data, part_body, P @ Tin)
        seg = R.seg(data)
        return _geom_mask(seg, part_g), _geom_mask(seg, grip_g)

    # region of interest: everywhere the part could appear over the search, minus the fingers
    roi = np.zeros_like(obs_grey)
    for dx in (-span[0], 0, span[0]):
        for dz in (-span[1], 0, span[1]):
            for ty in (-span[2], 0, span[2]):
                pm, _ = masks(candidate(dx, dz, ty)); roi |= pm
    roi = _dilate(roi, 12)
    obs = obs_grey & roi

    def score(Tin):
        pm, gm = masks(Tin)
        pm = pm & ~gm
        inter = (pm & obs).sum(); union = (pm | obs).sum()
        return inter / max(union, 1), int(pm.sum())

    best = (-1.0, 0.0, 0.0, 0.0, 0)
    for stage, (n, sc) in enumerate(((coarse, 1.0), (fine, 0.3))):
        cx, cz, ct = (0.0, 0.0, 0.0) if stage == 0 else best[1:4]
        for dx in np.linspace(-span[0], span[0], n[0]) * sc + cx:
            for dz in np.linspace(-span[1], span[1], n[1]) * sc + cz:
                for ty in np.linspace(-span[2], span[2], n[2]) * sc + ct:
                    iou, area = score(candidate(dx, dz, ty))
                    if iou > best[0]:
                        best = (iou, dx, dz, ty, area)
    iou, dx, dz, ty, area = best
    Tin = candidate(dx, dz, ty)
    info = {"iou": round(float(iou), 3), "dx_mm": round(1000 * dx, 1), "dz_mm": round(1000 * dz, 1),
            "tilt_deg": round(math.degrees(ty), 1), "obs_px": int(obs.sum()), "model_px": area}
    if refine is None:
        import os
        refine = os.environ.get("RC_INHAND_REFINE", "1") == "1"
    if refine:
        Tin, rinfo = _edge_refine(model, data, part_body, img, Tin, P, R, part_g, grip_g, roi)
        info.update(rinfo)
    return Tin, info


def _edge_refine(model, data, part_body, img, Tin0, P, R, part_g, grip_g, roi, iters=160):
    """Chamfer edge alignment: minimise the mean distance from the rendered part outline to image edges
    (Canny, fingers masked) over 5 DOF around Tin0: palm-frame offset (x, y, z) and tilt about palm x and y."""
    import cv2
    from scipy.optimize import minimize
    grey = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(grey, (3, 3), 0), 40, 110) > 0
    _set_part(model, data, part_body, P @ Tin0)
    fingers = _geom_mask(R.seg(data), grip_g)
    fingers = _dilate(fingers, 4)
    edges &= roi & ~fingers
    dist = cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)
    dist = np.minimum(dist, 12.0)   # robust: cap far outliers

    def pose(x):
        Rt = _rot((1, 0, 0), x[3]) @ _rot((0, 1, 0), x[4])
        return _T(Tin0[:3, 3] + x[:3], Rt @ Tin0[:3, :3])

    def cost(x):
        _set_part(model, data, part_body, P @ pose(x))
        seg = R.seg(data)
        pm = _geom_mask(seg, part_g) & ~fingers
        if pm.sum() < 50:
            return 50.0
        outline = pm & ~_erode(pm)
        return float(dist[outline].mean())

    x0 = np.zeros(5); c0 = cost(x0)
    scale = np.array([0.002, 0.001, 0.002, math.radians(2), math.radians(2)])
    simplex = np.vstack([np.zeros(5), np.eye(5)])   # one scaled unit per DOF (scipy's default is ~0 around 0)
    res = minimize(lambda z: cost(z * scale), np.zeros(5), method="Nelder-Mead",
                   options={"maxfev": iters, "xatol": 0.05, "fatol": 0.01, "initial_simplex": simplex})
    x = res.x * scale
    if res.fun > c0:   # never make it worse than the silhouette search
        x = x0
    Tin = pose(x)
    _set_part(model, data, part_body, P @ Tin)
    return Tin, {"edge_px_before": round(c0, 2), "edge_px_after": round(float(min(res.fun, c0)), 2),
                 "refine_mm": [round(1000 * v, 1) for v in x[:3]], "refine_deg": [round(math.degrees(v), 1) for v in x[3:]]}


def _erode(m: np.ndarray) -> np.ndarray:
    out = m.copy()
    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        out &= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def grasp_check(model, data, part_body: int, img: np.ndarray, Tin0: np.ndarray, opening: float,
                closed_free: float = 0.09, min_iou: float = 0.35) -> tuple[bool, str, dict]:
    """Is the part really in the hand? Two independent signals; both must agree.
    1. Gripper: a measured opening at (or below) the empty-closed stop means nothing is between the pads.
    2. Wrist camera: the part's silhouette must be found between the fingers (estimate_inhand IoU)."""
    if opening <= closed_free:
        return False, f"gripper closed on nothing (opening {opening:.3f} <= {closed_free})", {}
    Tin, info = estimate_inhand(model, data, part_body, img, Tin0)
    if info["iou"] < min_iou:
        return False, f"part not seen in the hand (IoU {info['iou']:.2f} < {min_iou})", info
    return True, "held", {**info, "Tin": Tin}


def _dilate(m: np.ndarray, r: int) -> np.ndarray:
    out = m.copy()
    for dy in range(-r, r + 1, 3):
        for dx in range(-r, r + 1, 3):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def estimate_part_xy(model, data, part_body: int, img: np.ndarray, hide_bodies=(), span=0.008,
                     coarse=9, fine=7) -> tuple[np.ndarray, dict]:
    """World xy of a part resting at a known height (e.g. a washer over a hole), from one wrist frame.

    Render-and-compare over xy offsets around the part's current pose in `data` (orientation kept). Pixels of
    the gripper and of `hide_bodies` (the held part) are excluded from both masks: they occlude the part."""
    R = _Renderer(model)
    part_g = _body_geoms(model, part_body)
    occl_g = np.concatenate([_gripper_geoms(model)] + [_body_geoms(model, b) for b in hide_bodies]) \
        if len(hide_bodies) else _gripper_geoms(model)
    j = model.body_jntadr[part_body]; adr = model.jnt_qposadr[j]
    p0 = data.qpos[adr:adr + 3].copy()
    obs_grey = grey_mask(img)

    def masks(dx, dy):
        data.qpos[adr:adr + 2] = p0[:2] + (dx, dy); mujoco.mj_forward(model, data)
        seg = R.seg(data)
        return _geom_mask(seg, part_g), _geom_mask(seg, occl_g)

    roi = np.zeros_like(obs_grey)
    for dx in (-span, 0, span):
        for dy in (-span, 0, span):
            pm, _ = masks(dx, dy); roi |= pm
    roi = _dilate(roi, 9)

    best = (-1.0, 0.0, 0.0)
    for stage, (n, sc) in enumerate(((coarse, 1.0), (fine, 0.25))):
        cx, cy = (0.0, 0.0) if stage == 0 else best[1:]
        for dx in np.linspace(-span, span, n) * sc + cx:
            for dy in np.linspace(-span, span, n) * sc + cy:
                pm, om = masks(dx, dy)
                vis = pm & ~om; obs = obs_grey & roi & ~om
                iou = (vis & obs).sum() / max((vis | obs).sum(), 1)
                if iou > best[0]:
                    best = (iou, dx, dy)
    iou, dx, dy = best
    data.qpos[adr:adr + 3] = p0; mujoco.mj_forward(model, data)
    xy = p0[:2] + (dx, dy)
    return xy, {"iou": round(float(iou), 3), "dx_mm": round(1000 * dx, 1), "dy_mm": round(1000 * dy, 1)}
