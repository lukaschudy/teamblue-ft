"""Option C inference: learned dense net -> keypoints/seg -> metric poses (fixture fit + side-cam self-calibration,
parts, seats, goal, wrist refinement)."""
import math, os, time, itertools
import cv2
import numpy as np, torch, torch.nn.functional as F
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from .kpdefs import *
from .net import Net, backbone_of

FIX_KP = fixture_keypoints()
FIX_CH = np.array([c for c, _ in FIX_KP]); FIX_LOC = np.array([l for _, l in FIX_KP])
UNIQUE = list(range(16)); CH_Z = {c: l[2] for c, l in FIX_KP}

def load_net(path, device):
    sd = torch.load(path, map_location="cpu"); net = Net(in_ch=sd["stem.0.weight"].shape[1], cc="cc.2.weight" in sd, backbone=backbone_of(sd)); net.load_state_dict(sd); net.eval().to(device)
    if device != "cpu": net = net.half()
    return net

@torch.no_grad()
def run_net(net, imgs, device, thr=0.25, topk=40, cams=None):
    x = torch.zeros(len(imgs), net.in_ch, 384, 640)
    for i, im in enumerate(imgs):
        x[i, :3, :360] = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255
        if net.in_ch > 3: x[i, 3, :360] = torch.from_numpy(geom_channel(cams[i]) if cams is not None else np.full((360, 640), -2.5, np.float32))
    x = x.to(device)
    if device != "cpu": x = x.half()
    o = net(x); seg, hm, off, z = o[:4]
    ccp = torch.softmax(o[4].float(), 1)[:, :, :180].half().cpu().numpy() if len(o) > 4 else None
    hm = torch.sigmoid(hm.float()); seg = torch.softmax(seg.float(), 1)
    keep = (F.max_pool2d(hm, 3, 1, 1) == hm) & (hm > thr); keep[:, :, 180:] = False
    out = []
    hmk = (hm * keep).flatten(2); sc, idx = hmk.topk(topk, -1)
    sc, idx = sc.cpu().numpy(), idx.cpu().numpy(); off = off.float().cpu().numpy(); z = z.float().cpu().numpy()
    segc = seg[:, :, :180].half().cpu().numpy()
    for b in range(len(imgs)):
        P = {}
        for c in range(NKP):
            L = []
            for s, i in zip(sc[b, c], idx[b, c]):
                if s <= thr: break
                v, u = divmod(int(i), 320)
                uu = (u + off[b, 2 * c, v, u] + 0.5) * 2; vv = (v + off[b, 2 * c + 1, v, u] + 0.5) * 2
                zz = z[b, ZCH.index(c), v, u] / 10 if c in ZCH else CH_Z.get(c, 0.0)
                L.append((uu, vv, float(s), float(zz), u, v))
            P[c] = L
        out.append({"kp": P, "seg": segc[b], **({"cc": ccp[b]} if ccp is not None else {})})
    return out

# ------------------------------------------------------------------ cameras
def cam_with(cam, d):
    """Side cam corrected by d = (rotvec 3, dt 3): R' = Rot(rv) R, t' = t + dt."""
    R = Rotation.from_rotvec(d[:3]).as_matrix() @ np.asarray(cam["R_wc"]); return {"K": cam["K"], "R_wc": R, "t_wc": np.asarray(cam["t_wc"]) + d[3:]}

def rigid2d(q, p):
    """(x, y, yaw) mapping fixture-local q (n,2) onto world p (n,2)."""
    qc, pc = q.mean(0), p.mean(0); A = (q - qc).T @ (p - pc)
    yaw = math.atan2(A[0, 1] - A[1, 0], A[0, 0] + A[1, 1]); c, s = math.cos(yaw), math.sin(yaw)
    t = pc - np.array([[c, -s], [s, c]]) @ qc; return t[0], t[1], yaw

def fixture_obs(dets, views):
    O = []  # (view, channel, u, v, score)
    for v in views:
        for c in range(17):
            for (u, w, s, z, _, _) in dets[v]["kp"][c]: O.append((v, c, u, w, s))
    return O

def assoc(O, cams, pose):
    """Model index for each observation (nearest model point of that channel in px), or -1."""
    W = fix_to_world(*pose, FIX_LOC); res = []
    proj = {v: project(cams[v], W)[0] for v in cams}
    for (v, c, u, w, s) in O:
        ii = np.where(FIX_CH == c)[0]; d = np.hypot(*(proj[v][ii] - [u, w]).T)
        j = int(np.argmin(d)); res.append((ii[j], d[j]))
    return res

def solve_fixture(dets, cams, side, wide_prior=True, init=None):
    """Joint fit of fixture (x, y, yaw) and side-camera corrections from fixture keypoints."""
    views = ["wrist"] + side
    O = fixture_obs(dets, views)
    if not O: return None, cams, {}
    # --- init: RANSAC over pairs of unique-channel detections back-projected to their known heights (wrist first)
    best = None
    if init is not None: best = (0, init)
    for pref in (["wrist"], views):
        U = [(v, c, u, w, s) for (v, c, u, w, s) in O if c in UNIQUE and v in pref]
        if len(U) < 2: continue
        P = np.array([backproject(cams[v], [u, w], CH_Z[c])[:2] for (v, c, u, w, s) in U])
        Q = np.array([FIX_LOC[np.where(FIX_CH == c)[0][0], :2] for (v, c, u, w, s) in U])
        tol = 0.012 if pref == ["wrist"] else 0.04
        for i, j in itertools.combinations(range(len(U)), 2):
            if U[i][1] == U[j][1] or np.linalg.norm(Q[i] - Q[j]) < 0.05: continue
            pose = rigid2d(Q[[i, j]], P[[i, j]])
            W = fix_to_world(*pose, np.c_[Q, np.zeros(len(Q))])[:, :2]
            inl = np.linalg.norm(W - P, axis=1) < tol
            sc = sum(U[k][4] for k in np.where(inl)[0])
            if best is None or sc > best[0]:
                if inl.sum() >= 2: pose = rigid2d(Q[inl], P[inl])
                best = (sc, pose)
        if best is not None and pref == ["wrist"] and best[0] > 2.0: break
    if best is None: return None, cams, {}
    pose = np.array(best[1]); dcam = np.zeros(6 * len(side))
    sig_t, sig_r = (0.02, math.radians(2.0)) if wide_prior else (0.012, math.radians(1.2))
    for it in range(3):
        C = dict(cams); C.update({v: cam_with(cams[v], dcam[6 * k:6 * k + 6]) for k, v in enumerate(side)})
        A = assoc(O, C, pose); gate = [40, 20, 10][it]
        sel = [(o, a[0]) for o, a in zip(O, A) if a[1] < (gate * (2 if o[0] != "wrist" else 1))]
        if len(sel) < 3: break
        def res(th):
            ps, dc = th[:3], th[3:]
            CC = {"wrist": cams["wrist"]}; CC.update({v: cam_with(cams[v], dc[6 * k:6 * k + 6]) for k, v in enumerate(side)})
            W = fix_to_world(*ps, FIX_LOC); r = []
            for (v, c, u, w, s), j in sel:
                uv, _ = project(CC[v], W[j]); r += list((uv - [u, w]) * math.sqrt(s) / 1.0)
            for k in range(len(side)):
                r += list(dc[6 * k:6 * k + 3] / sig_r * 1.0) + list(dc[6 * k + 3:6 * k + 6] / sig_t * 1.0)
            return np.array(r)
        sol = least_squares(res, np.r_[pose, dcam], loss="soft_l1", f_scale=2.0, max_nfev=200)
        pose, dcam = sol.x[:3], sol.x[3:]
    C = dict(cams); C.update({v: cam_with(cams[v], dcam[6 * k:6 * k + 6]) for k, v in enumerate(side)})
    nw = sum(1 for (o, _) in sel if o[0] == "wrist") if 'sel' in dir() else 0
    return pose, C, {"n_wrist": nw}

# ------------------------------------------------------------------ parts
def part_class(seg, u, v, r=4):
    win = seg[CLS_PART0:, max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1].astype(np.float32)
    if win.size == 0: return None
    p = win.reshape(len(PART_IDS), -1).sum(1); return p / max(p.sum(), 1e-6), float(win.sum(0).max())

def nearest(L, uv, maxd):
    best = None
    for k in L:
        d = math.hypot(k[0] - uv[0], k[1] - uv[1])
        if d < maxd and (best is None or d < best[0]): best = (d, k)
    return best[1] if best else None

SIZE_SIG = float(os.environ.get("OPTC_SIZE_SIG", 0.0))
FERET_BIAS = float(os.environ.get("OPTC_FERET_BIAS", 0.0))

def feret_size(seg, cam, iu, iv, z, rmax=0.045):
    """Max Feret diameter (m) of the part-mask component through grid cell (iu, iv), on plane z."""
    pm = seg[CLS_PART0:].astype(np.float32).sum(0) > 0.5
    n, lab = cv2.connectedComponents(pm.astype(np.uint8), connectivity=4)
    win = lab[max(iv - 4, 0):iv + 5, max(iu - 4, 0):iu + 5]; win = win[win > 0]
    if len(win) == 0: return None
    vv, uu = np.nonzero(lab == np.bincount(win).argmax())
    if len(vv) < 6 or len(vv) > 4000: return None
    pts = np.stack([(uu + 0.5) * 2, (vv + 0.5) * 2], -1)
    W = backproject(cam, pts, z)[:, :2]; c = backproject(cam, [(iu + 0.5) * 2, (iv + 0.5) * 2], z)[:2]
    W = W[np.linalg.norm(W - c, axis=1) < rmax]
    if len(W) < 6: return None
    h = cv2.convexHull(W.astype(np.float32)).reshape(-1, 2)
    return float(np.max(np.linalg.norm(h[:, None] - h[None], axis=-1)))

def size_reweight(probs, kind, F):
    q = probs.astype(np.float64).copy()
    for k, pid in enumerate(PART_IDS):
        if KIND[pid] != kind: continue
        g = PART_GEOM[pid]; fe = g["od"] if kind == "washer" else g["af"] * 2 / math.sqrt(3)
        q[k] *= math.exp(-0.5 * ((F - fe) / SIZE_SIG) ** 2) + 1e-6
    return q / q.sum() * probs.sum()

def view_parts(det, cam, view):
    P = det["kp"]; seg = det["seg"]; out = []
    anchors = list(P[KP_ORIGIN])
    for (u, w, s, z, iu, iv) in anchors:
        pc = part_class(seg, iu, iv)
        if pc is None or pc[1] < 0.3: continue
        probs = pc[0]
        if "cc" in det:  # instance identity head at the origin keypoint (3x3 mean), mixed with the seg vote
            q = det["cc"][:, max(iv - 1, 0):iv + 2, max(iu - 1, 0):iu + 2].astype(np.float32).reshape(len(PART_IDS), -1).mean(1)
            probs = CC_W * q / max(q.sum(), 1e-6) + (1 - CC_W) * probs
        pid = PART_IDS[int(np.argmax(probs))]; kind = KIND[pid]
        X = backproject(cam, [u, w], z)
        d = {"pos": X, "probs": probs, "score": s, "view": view, "kind": kind}
        scale = 60 if view == "wrist" else 45
        if kind == "bolt":
            h = nearest(P[KP_HEAD], (u, w), scale); t = nearest(P[KP_TIP], (u, w), scale)
            Hh = backproject(cam, h[:2], h[3]) if h else None; Tt = backproject(cam, t[:2], t[3]) if t else None
            if Hh is not None and Tt is not None: ax = Hh - Tt
            elif Hh is not None: ax = Hh - X
            elif Tt is not None: ax = X - Tt
            else: ax = None
            if ax is not None:
                d["axis"] = ax / (np.linalg.norm(ax) + 1e-9)
                el = math.degrees(math.atan2(ax[2], np.linalg.norm(ax[:2]) + 1e-9))
                d["yaw"] = math.atan2(ax[1], ax[0])
                d["state"] = "lying" if abs(el) < 20 else ("leaning" if abs(el) < 64 else ("head_up" if el > 0 else "standing"))
                if d["state"] in ("head_up", "standing") and (Hh is not None or Tt is not None):  # vertical: xy from the visible end
                    top = Hh if Hh is not None else Tt
                    if VERT_XY:  # free vertical bolt: re-cast the upper end and the origin at their known heights
                        top = Hh if d["state"] == "head_up" else Tt
                        top = top if top is not None else (Hh if Hh is not None else Tt)
                        zt = 2 * PART_GEOM[pid]["half"]; kp = h if top is Hh else t
                        if abs(top[2] - zt) < 0.02:
                            top = backproject(cam, kp[:2], zt)
                            if abs(X[2] - zt / 2) < 0.02: top = 0.5 * (top + backproject(cam, [u, w], zt / 2))
                    d["pos"] = np.r_[top[:2], X[2]]
            else: d["state"] = "lying"
        elif kind == "nut":
            fs = [f for f in P[KP_FACE] if math.hypot(f[0] - u, f[1] - w) < scale * 0.6]
            fs3 = [backproject(cam, f[:2], f[3]) for f in fs]
            edge = len(fs3) >= 2 and abs(fs3[0][2] - fs3[1][2]) < 0.006 and np.linalg.norm(fs3[0][:2] - fs3[1][:2]) > 0.006
            d["edge"] = bool(edge)
            if edge or z > PART_GEOM[pid]["t"] / 2 + 0.006:
                d["state"] = "on_edge"
                if edge:
                    a = fs3[0] - fs3[1]; d["yaw"] = math.atan2(a[1], a[0]) - math.pi / 2; d["axis"] = np.r_[a[:2], 0] / (np.linalg.norm(a[:2]) + 1e-9)
            else:
                d["state"] = "flat"
                cs = [c for c in P[KP_NUTCORNER] if math.hypot(c[0] - u, c[1] - w) < scale * 0.7]
                Rc = PART_GEOM[pid]["af"] / 2 / math.cos(math.pi / 6)
                if cs:
                    ang = []
                    for c in cs:
                        Y = backproject(cam, c[:2], c[3]); a = math.atan2(Y[1] - X[1], Y[0] - X[0]) - math.pi / 2
                        if CORNER_RING and not (0.6 * Rc < math.hypot(Y[0] - X[0], Y[1] - X[1]) < 1.4 * Rc): continue  # other parts' corners
                        ang.append(6 * a)
                if cs and ang:
                    m = math.atan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))) / 6; d["yaw"] = m
        else:
            d["state"] = "flat"; d["yaw"] = 0.0
        if view == "wrist" and d["state"] == "flat" and kind in ("washer", "nut"):
            F = feret_size(seg, cam, iu, iv, PART_GEOM[pid]["t"] + (X[2] - PART_GEOM[pid]["t"] / 2), 0.045)
            if F is not None: d["feret"] = F
        out.append(d)
    # head-up bolts seated in a bore: origin hidden inside the bore, so anchor on orphan high head peaks
    used = [(d0["pos"], d0["kind"]) for d0 in out]
    for (u, w, s, z, iu, iv) in P[KP_HEAD]:
        if z < ORPHAN_HEAD_Z or s < 0.5: continue
        Hh = backproject(cam, [u, w], z)
        if any(np.linalg.norm(p[:2] - Hh[:2]) < 0.02 for p, _ in used): continue
        pc = part_class(seg, iu, iv, r=3)
        if pc is None or pc[1] < 0.3: continue
        probs = pc[0].copy(); probs[[k for k, pid in enumerate(PART_IDS) if KIND[pid] != "bolt"]] *= 0.05
        if probs.sum() < 1e-3: continue
        out.append({"pos": np.r_[Hh[:2], z - 0.03], "probs": probs, "score": s, "view": view, "kind": "bolt",
                    "axis": np.r_[0.0, 0.0, 1.0], "yaw": 0.0, "state": "head_up"}); used.append((Hh, "bolt"))
    return out

SEAT_PRIOR = int(os.environ.get("OPTC_SEAT_PRIOR", 1))
VERT_XY = int(os.environ.get("OPTC_VERT_XY", 0))   # v9 default 1: its upper-end re-cast moved standing bolts off by cm in wide views (washer-on-bolt and standing-bolt tasks scored lower); 0 = v8_1 behaviour
CORNER_RING = int(os.environ.get("OPTC_CORNER_RING", 0))  # experimental; enable once validated
CC_W = float(os.environ.get("OPTC_CC_W", 0.7))
ORPHAN_HEAD_Z = float(os.environ.get("OPTC_ORPHAN_HEAD_Z", 0.08))

def seat_for(pos, kind, seats):
    for sid, s in seats.items():
        if s["kind"] == "tray":
            if s["in"](pos[:2]) and pos[2] < 0.08: return sid
        else:
            r = s["r"]
            if math.hypot(pos[0] - s["xy"][0], pos[1] - s["xy"][1]) < r + 0.006 and s["floor_z"] - 0.06 < pos[2] < s["top_z"] + 0.08: return sid
    return None

def make_seats(pose):
    sp = spec(); fx, fy, fyaw = pose; S = {}
    tr = sp["tray"]; xr, yr = [v * MM for v in tr["inner_x"]], [v * MM for v in tr["inner_y"]]
    def in_tray(xy, xr=xr, yr=yr):
        c, s = math.cos(fyaw), math.sin(fyaw); dx, dy = xy[0] - fx, xy[1] - fy; lx, ly = c * dx + s * dy, -s * dx + c * dy
        return xr[0] <= lx <= xr[1] and yr[0] <= ly <= yr[1]
    cxy = fix_to_world(fx, fy, fyaw, [np.mean(xr), np.mean(yr), 0])
    S["tray"] = {"kind": "tray", "xy": cxy[:2], "in": in_tray}
    top = sp["block"]["top_z"] * MM
    for b in sp["bores"]:
        S[b["id"]] = {"kind": "hole_vertical", "xy": fix_to_world(fx, fy, fyaw, [b["xy"][0] * MM, b["xy"][1] * MM, 0])[:2],
                      "r": b["diameter"] * MM / 2, "floor_z": b["floor_z"] * MM, "top_z": top}
    for p in sp["hex_pockets"]:
        S[p["id"]] = {"kind": "hex_pocket", "xy": fix_to_world(fx, fy, fyaw, [p["xy"][0] * MM, p["xy"][1] * MM, 0])[:2],
                      "r": p["across_flats"] * MM / 2, "floor_z": p["floor_z"] * MM, "top_z": top, "yaw": fyaw}
    return S

def fuse(dets_by_view, seats):
    D = [d for L in dets_by_view for d in L]
    D.sort(key=lambda d: (d["view"] != "wrist", -d["score"]))
    clusters = []
    for d in D:
        for c in clusters:
            if np.linalg.norm(c[0]["pos"][:2] - d["pos"][:2]) < 0.03 and (KIND[PART_IDS[int(np.argmax(c[0]["probs"]))]] == d["kind"] or d["view"] != c[0]["view"]):
                if d["view"] != c[0]["view"] or np.linalg.norm(c[0]["pos"][:2] - d["pos"][:2]) < 0.012: c.append(d); break
        else: clusters.append([d])
    out = []
    for c in clusters:
        head = c[0]; probs = sum(x["probs"] * (2.0 if x["view"] == "wrist" else 1.0) * x["score"] for x in c)
        pid = PART_IDS[int(np.argmax(probs))]
        if head["view"] == "wrist": pos = head["pos"]
        else:
            w = np.array([x["score"] for x in c if x["view"] != "wrist"]); pos = np.average([x["pos"] for x in c if x["view"] != "wrist"], 0, w)
        if max(x["score"] for x in c) < 0.35 and len(c) == 1: continue
        yaw_src = next((x for x in c if "yaw" in x), head)
        p = {"part_id": pid, "pos": [float(v) for v in pos], "yaw": float(yaw_src.get("yaw", 0.0)), "state": yaw_src.get("state", "lying"),
             "nviews": len(c)}
        if "axis" in yaw_src: p["axis"] = [float(v) for v in yaw_src["axis"]]
        fr = [x["feret"] for x in c if "feret" in x]
        if fr:
            p["feret"] = fr[0]
            if SIZE_SIG > 0:
                probs = size_reweight(probs, KIND[pid], fr[0] - FERET_BIAS); pid = PART_IDS[int(np.argmax(probs))]; p["part_id"] = pid
        p["probs"] = [round(float(v), 4) for v in probs / probs.sum()]
        p["seat"] = seat_for(pos, KIND[pid], seats) if seats else None
        if KIND[pid] == "nut" and p["state"] == "on_edge" and (p["seat"] or "").startswith("hex") and not any(x.get("edge") for x in c):
            p["state"] = "flat"
        st = seats.get(p["seat"]) if (seats and SEAT_PRIOR) else None
        if st is not None and st["kind"] == "hex_pocket" and KIND[pid] == "nut":  # seated nuts sit flats-to-flats: yaw = fixture yaw + 30 deg (mod 60)
            p["state"] = "flat"; p["yaw"] = float(st["yaw"] + math.pi / 6)
        if st is not None and st["kind"] == "hole_vertical" and KIND[pid] == "bolt":  # a bolt in a bore stands head-up
            p["state"] = "head_up"; p["axis"] = [0.0, 0.0, 1.0]
        out.append(p)
    return drop_washer_echo(out)

def drop_washer_echo(out, r=0.10, zmin=0.05):
    """A seated washer is often echoed as a second, free washer of the same size a few cm away on the fixture
    top (wrong-height triangulation in one view); keep the seated one."""
    seated = [q for q in out if q["seat"] and KIND[q["part_id"]] == "washer"]
    return [p for p in out if not (KIND[p["part_id"]] == "washer" and not p["seat"] and p["pos"][2] > zmin and any(
        q["part_id"] == p["part_id"] and np.linalg.norm(np.subtract(q["pos"][:2], p["pos"][:2])) < r for q in seated))]

# ------------------------------------------------------------------ sample-level
def estimate(net, imgs, cams, device, side=("left", "right"), init=None, use_views=("wrist", "left", "right")):
    t0 = time.perf_counter()
    vs = list(use_views); R = run_net(net, [imgs[v] for v in vs], device, cams=[cams[v] for v in vs]); dets = dict(zip(vs, R))
    if device != "cpu": torch.cuda.synchronize()
    t_net = time.perf_counter() - t0
    side = [v for v in side if v in vs]
    t1 = time.perf_counter(); pose, C, info = solve_fixture(dets, cams, side, init=init); t_fix = time.perf_counter() - t1
    t2 = time.perf_counter()
    seats = make_seats(pose) if pose is not None else None
    parts = fuse([view_parts(dets[v], C[v], v) for v in vs], seats); t_parts = time.perf_counter() - t2
    return {"pose": pose, "cams": C, "parts": parts, "dets": dets, "t_net": t_net, "t_fix": t_fix, "t_parts": t_parts, "info": info}

def refine(E, cams, target):
    """Seat centre xy + pocket yaw for the survey target: seat-centre keypoint seen by the wrist camera near the
    fixture-fit prediction, local re-fit of the fixture from wrist keypoints near the target."""
    pose = E["pose"]; seats = make_seats(pose); s = seats[target]; ch = SEAT_KP[target]
    det = E["dets"]["wrist"]; top = spec()["block"]["top_z"] * MM
    uv0, _ = project(cams["wrist"], np.r_[s["xy"], top])
    k = nearest(det["kp"][ch], uv0, 60)
    xy = backproject(cams["wrist"], k[:2], top)[:2] if k else np.asarray(s["xy"])
    yaw = float(pose[2])
    if target.startswith("hex"):  # pocket yaw from the rim corners around this pocket (mod 60 deg)
        cs = [c for c in det["kp"][16] if math.hypot(c[0] - (k[0] if k else uv0[0]), c[1] - (k[1] if k else uv0[1])) < 140]
        if len(cs) >= 3:
            ang = [6 * math.atan2(*(backproject(cams["wrist"], c[:2], top)[:2] - xy)[::-1]) for c in cs]
            w = [c[2] for c in cs]; m = math.atan2(np.average(np.sin(ang), weights=w), np.average(np.cos(ang), weights=w)) / 6
            yaw = yaw + ((m - yaw + math.pi / 6) % (math.pi / 3) - math.pi / 6)
    return {"xy": [float(xy[0]), float(xy[1])], "yaw": yaw}
