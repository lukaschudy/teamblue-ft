"""Shared definitions for option C: seg classes, fixture/part keypoints, camera helpers."""
import json, math, os
import numpy as np

PART_IDS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30",
            "nut_m36", "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
CLS_BG, CLS_FIX, CLS_ROBOT = 0, 1, 2
CLS_PART0 = 3
NCLS = CLS_PART0 + len(PART_IDS)
KIND = {p: p.split("_")[0] for p in PART_IDS}
# geometry (m): bolt total half-length along body x (mesh bbox), nut/washer thickness, across-flats/OD
PART_GEOM = {
    "bolt_m16x50": dict(half=0.030, d=0.016, af=0.024), "bolt_m24x70": dict(half=0.0425, d=0.024, af=0.036),
    "bolt_m30x100": dict(half=0.0575, d=0.030, af=0.046),
    "nut_m12": dict(t=0.0108, af=0.018), "nut_m16": dict(t=0.0148, af=0.024), "nut_m20": dict(t=0.018, af=0.030),
    "nut_m24": dict(t=0.0215, af=0.036), "nut_m30": dict(t=0.0256, af=0.046), "nut_m36": dict(t=0.031, af=0.055),
    "washer_m12": dict(t=0.0025, od=0.024), "washer_m16": dict(t=0.003, od=0.030), "washer_m20": dict(t=0.003, od=0.037),
    "washer_m33": dict(t=0.005, od=0.060)}

MM = 0.001
_SPEC = None
def spec():
    global _SPEC
    if _SPEC is None:
        here = os.path.dirname(os.path.abspath(__file__))
        for p in (os.path.join(here, "fixture_v3.json"),
                  os.path.join(here, "..", "reality-check-practice", "engine", "rc_engine", "assets", "fixture", "fixture_v3.json")):
            if os.path.exists(p): _SPEC = json.load(open(p)); break
    return _SPEC

def fixture_keypoints():
    """[(channel, local xyz m)] fixture keypoints in the fixture frame (origin footprint centre on table)."""
    s = spec(); top = s["block"]["top_z"] * MM; K = []
    bx0, bx1 = s["block"]["x"]; by0, by1 = s["block"]["y"]; fx, fy = s["footprint"][0] / 2, s["footprint"][1] / 2
    for i, (x, y) in enumerate([(bx0, by0), (bx0, by1), (bx1, by0), (bx1, by1)]): K.append((i, (x * MM, y * MM, top)))
    for i, (x, y) in enumerate([(-fx, -fy), (-fx, fy), (fx, -fy), (fx, fy)]): K.append((4 + i, (x * MM, y * MM, 0.0)))
    wz = s["tray"]["wall_top_z"] * MM
    K.append((8, (-fx * MM, -fy * MM, wz))); K.append((9, (-fx * MM, fy * MM, wz)))
    for i, b in enumerate(s["bores"]): K.append((10 + i, (b["xy"][0] * MM, b["xy"][1] * MM, top)))
    for i, p in enumerate(s["hex_pockets"]): K.append((13 + i, (p["xy"][0] * MM, p["xy"][1] * MM, top)))
    for p in s["hex_pockets"]:  # pocket rim corners (flats face +-y -> corners along +-x)
        R = (0.5 * p["across_flats"] + p["mouth_chamfer"]) / math.cos(math.pi / 6) * MM
        for k in range(6):
            a = k * math.pi / 3; K.append((16, (p["xy"][0] * MM + R * math.cos(a), p["xy"][1] * MM + R * math.sin(a), top)))
    return K

SEAT_KP = {"bore_m24": 10, "bore_m16": 11, "bore_m30": 12, "hex_m30": 13, "hex_m36": 14, "hex_m24": 15}
KP_ORIGIN, KP_HEAD, KP_TIP, KP_FACE, KP_NUTCORNER = 17, 18, 19, 20, 21
NKP = 22
ZCH = [KP_ORIGIN, KP_HEAD, KP_TIP, KP_FACE, KP_NUTCORNER]  # channels with a z regression map

def quat2mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])

def part_keypoints(p):
    """[(channel, world xyz)] for a GT part dict (pos, quat, part_id, state)."""
    pos = np.array(p["pos"]); R = quat2mat(p["quat"]); g = PART_GEOM[p["part_id"]]; k = KIND[p["part_id"]]
    out = [(KP_ORIGIN, pos)]
    if k == "bolt":
        out += [(KP_HEAD, pos + R[:, 0] * g["half"]), (KP_TIP, pos - R[:, 0] * g["half"])]
    else:
        out += [(KP_FACE, pos + R[:, 2] * g["t"] / 2), (KP_FACE, pos - R[:, 2] * g["t"] / 2)]
        if k == "nut" and abs(R[2, 2]) > 0.9:
            sgn = 1 if R[2, 2] > 0 else -1; Rc = g["af"] / 2 / math.cos(math.pi / 6)
            for i in range(6):
                a = math.pi / 2 + i * math.pi / 3
                out.append((KP_NUTCORNER, pos + R @ np.array([Rc * math.cos(a), Rc * math.sin(a), sgn * g["t"] / 2])))
    return out

def fix_to_world(fx, fy, fyaw, local):
    local = np.asarray(local, float); c, s = math.cos(fyaw), math.sin(fyaw)
    x = fx + c * local[..., 0] - s * local[..., 1]; y = fy + s * local[..., 0] + c * local[..., 1]
    return np.stack([x, y, local[..., 2]], -1)

def project(cam, Xw):
    K = np.asarray(cam["K"]); R = np.asarray(cam["R_wc"]); t = np.asarray(cam["t_wc"])
    Xc = (np.asarray(Xw) - t) @ R
    uv = Xc[..., :2] / Xc[..., 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, Xc[..., 2]

def backproject(cam, uv, z):
    """Ray through pixel(s) uv intersected with the plane world z."""
    K = np.asarray(cam["K"]); R = np.asarray(cam["R_wc"]); t = np.asarray(cam["t_wc"])
    uv = np.asarray(uv, float)
    d = np.stack([(uv[..., 0] - K[0, 2]) / K[0, 0], (uv[..., 1] - K[1, 2]) / K[1, 1], np.ones(uv.shape[:-1])], -1) @ R.T
    lam = (np.asarray(z) - t[2]) / d[..., 2]
    return t + lam[..., None] * d

def geom_channel(cam, H=360, W=640, zmax=5.0):
    """Per-pixel log distance (m) along the viewing ray to the table plane z=0, centred: log(d / 0.5). Rays that
    miss the table are capped at zmax. Gives the net metric scale (mm per pixel) for size-based identity."""
    K = np.asarray(cam["K"], float); R = np.asarray(cam["R_wc"], float); t = np.asarray(cam["t_wc"], float)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    d = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1) @ R.T
    lam = -t[2] / np.where(d[..., 2] < -1e-6, d[..., 2], -1e-6)
    dist = np.clip(lam * np.linalg.norm(d, axis=-1), 0.05, zmax)
    return np.log(dist / 0.5).astype(np.float32)

def cam_from_vec(v):
    v = np.asarray(v, float); return {"K": v[:9].reshape(3, 3), "R_wc": v[9:18].reshape(3, 3), "t_wc": v[18:21]}
