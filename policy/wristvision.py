"""Wrist-camera perception at a survey pose (camera pose exact from FK on the vendored robot model)."""
from __future__ import annotations
import math
import cv2
import mujoco
import numpy as np

W, H = 640, 360
TOP_Z = 0.115


class WristCam:
    def __init__(self, planner, base_z):
        self.P, self.base_z = planner, base_z
        self.cid = planner.m.camera("wrist").id
        self.f = 0.5 * H / math.tan(math.radians(planner.m.cam_fovy[self.cid]) / 2)

    def set_q(self, q):
        m, d = self.P.m, self.P.d
        d.qpos[:6] = q; mujoco.mj_kinematics(m, d); mujoco.mj_camlight(m, d)
        self.pos = d.cam_xpos[self.cid] + [0, 0, self.base_z]
        self.R = d.cam_xmat[self.cid].reshape(3, 3).copy()
        return self

    def to_plane(self, u, v, z):
        u = np.asarray(u, float); v = np.asarray(v, float)
        dc = np.stack([(u - W / 2) / self.f, -(v - H / 2) / self.f, -np.ones_like(u)], -1)
        dw = dc @ self.R.T
        t = (z - self.pos[2]) / dw[..., 2]
        return self.pos + t[..., None] * dw

    def project(self, X):
        Xc = (np.asarray(X) - self.pos) @ self.R
        return np.stack([W / 2 + self.f * Xc[..., 0] / -Xc[..., 2], H / 2 - self.f * Xc[..., 1] / -Xc[..., 2]], -1)


def cyan_mask(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return (hsv[..., 0] > 80) & (hsv[..., 0] < 105) & (hsv[..., 1] > 80)


def fixture_pose(img, cam, nominal_yaw):
    """Fit the block's top face (151 x 230 mm, fixture-local x in [-26, 125]) to cyan pixels on z=0.115."""
    m = cyan_mask(img).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    v, u = np.nonzero(lab == i)
    p = cam.to_plane(u, v, TOP_Z)[:, :2].astype(np.float32)
    (cx, cy), (w, h), ang = cv2.minAreaRect(p)
    # candidate yaws of fixture +x: the rect axis directions, choose nearest to nominal
    best = None
    for k in range(4):
        yaw = math.radians(ang) + k * math.pi / 2
        dyaw = (yaw - nominal_yaw + math.pi) % (2 * math.pi) - math.pi
        if best is None or abs(dyaw) < abs(best[1]):
            best = (yaw, dyaw)
    yaw = nominal_yaw + best[1]
    return np.array([cx, cy]), yaw, p


def find_parts(img, cam, xlim=(0.35, 1.05), ylim=(-0.65, 0.05), z=0.012):
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    m = (hsv[..., 1] < 70) & (hsv[..., 2] > 140)
    cy = cv2.dilate(cyan_mask(img).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    m &= ~cy
    vv, uu = np.mgrid[0:H, 0:W]
    p = cam.to_plane(uu, vv, z)
    m &= (p[..., 0] > xlim[0]) & (p[..., 0] < xlim[1]) & (p[..., 1] > ylim[0]) & (p[..., 1] < ylim[1])
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    parts = []
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] < 30:
            continue
        pts = p[lab == i][:, :2]
        c = pts.mean(0); ev, evec = np.linalg.eigh(np.cov((pts - c).T) + 1e-9 * np.eye(2))
        L, Wd = 4 * math.sqrt(ev[1]), 4 * math.sqrt(ev[0])
        parts.append(dict(xy=c, axis=evec[:, 1], length=L, width=Wd, area=float(len(pts)) * 1.0, elong=L / max(Wd, 1e-3)))
    return parts
