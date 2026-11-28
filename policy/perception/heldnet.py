"""In-hand pose regressor for a part held in the 2F-140: fixed wrist-camera crop (the camera is rigid to the palm),
ResNet18 trunk, spatial (not pooled) head + part-id embedding -> part origin in palm frame, part z axis, 6-fold nut yaw,
with per-output log-variance (used as confidence)."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
PIDS = ["bolt_m16x50", "bolt_m24x70", "bolt_m30x100", "nut_m16", "nut_m24", "nut_m30", "nut_m36",
        "washer_m16", "washer_m24", "washer_m30", "washer_m33", "washer_m36"]
NUT = [3, 4, 5, 6]; BOLT = [0, 1, 2]
CROP = (120, 360, 160, 480)
ND = 8
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

def crop(im): return np.ascontiguousarray(im[CROP[0]:CROP[1], CROP[2]:CROP[3]])
def to_t(xu8):
    x = xu8.permute(0, 3, 1, 2).float() / 255
    return (x - MEAN.to(x.device)) / STD.to(x.device)

def targets(Tp, pid):
    Tp = np.asarray(Tp); p = Tp[:3, 3]; z = (Tp[:3, 0] if pid in BOLT else Tp[:3, 2]).copy(); x = Tp[:3, 0]
    if pid not in BOLT and z[2] > 0: z = -z
    yaw = math.atan2(x[1], x[0])
    return np.r_[p, z, math.sin(6 * yaw), math.cos(6 * yaw)].astype(np.float32)

def norm_stats(Y, P):
    mu = np.zeros((len(PIDS), ND), np.float32); sd = np.ones((len(PIDS), ND), np.float32)
    g_mu, g_sd = Y.mean(0), Y.std(0) + 1e-6
    for k in range(len(PIDS)):
        m = P == k
        mu[k] = Y[m].mean(0) if m.sum() > 20 else g_mu
        sd[k] = np.maximum(Y[m].std(0) if m.sum() > 20 else g_sd, [2e-3] * 3 + [0.02] * 3 + [0.1] * 2)
    mu[:, 6:] = 0; sd[:, 6:] = 0.5
    return mu, sd

class HeldNet(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights="IMAGENET1K_V1" if pretrained else None)
        self.trunk = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1, r.layer2, r.layer3, r.layer4)
        self.red = nn.Sequential(nn.Conv2d(512, 32, 1), nn.ReLU(True))
        self.emb = nn.Embedding(len(PIDS), 64)
        self.mlp = nn.Sequential(nn.Linear(32 * 8 * 10 + 64, 512), nn.ReLU(True), nn.Linear(512, 256), nn.ReLU(True),
                                 nn.Linear(256, len(PIDS) * ND * 2))
        self.register_buffer("mu", torch.zeros(len(PIDS), ND)); self.register_buffer("sd", torch.ones(len(PIDS), ND))
    def forward(self, x, pid):
        f = self.red(self.trunk(x)).flatten(1)
        o = self.mlp(torch.cat([f, self.emb(pid)], 1)).view(-1, len(PIDS), ND * 2)
        return o[torch.arange(len(pid), device=o.device), pid]          # (B, 16): mean(8), logvar(8), normalized

def loss(out, y, pid, mu, sd):
    t = (y - mu[pid]) / sd[pid]; m, lv = out[:, :ND], out[:, ND:].clamp(-12, 6)
    w = torch.ones_like(t); nut = torch.zeros(len(pid), dtype=torch.bool, device=pid.device)
    for k in NUT: nut |= pid == k
    w[:, 6:] = nut[:, None].float()
    return (w * (0.5 * (m - t) ** 2 * torch.exp(-lv) + 0.5 * lv + 0.1 * (m - t).abs())).sum(1).mean()

def augment(x):
    B = len(x); d = x.device
    x = x * (1 + 0.25 * (torch.rand(B, 1, 1, 1, device=d) - 0.5)) + 0.3 * (torch.rand(B, 3, 1, 1, device=d) - 0.5)
    return x + 0.05 * torch.randn_like(x)

@torch.no_grad()
def predict(net, X, P, dev, bs=128):
    net.eval(); M, S = [], []
    for i in range(0, len(X), bs):
        x = to_t(torch.from_numpy(X[i:i + bs]).to(dev)); p = torch.from_numpy(np.asarray(P[i:i + bs])).to(dev)
        o = net(x, p).float(); mu, sd = net.mu[p], net.sd[p]
        M.append((o[:, :ND] * sd + mu).cpu().numpy()); S.append((torch.exp(0.5 * o[:, ND:].clamp(-12, 6)) * sd).cpu().numpy())
    return dict(mean=np.concatenate(M), sig=np.concatenate(S))

def decode(m):
    """mean vector -> (p (3,), z axis (3,), yaw mod 60deg)"""
    z = m[3:6] / max(np.linalg.norm(m[3:6]), 1e-9)
    return m[:3], z, math.atan2(m[6], m[7]) / 6

def errs(pr, Y, P):
    e = []
    for m, y, k in zip(pr["mean"], Y, P):
        p, z, yw = decode(m); pt, zt, ywt = decode(y)
        dy = (yw - ywt + math.pi / 6) % (math.pi / 3) - math.pi / 6
        e.append((1000 * np.linalg.norm(p[:2] - pt[:2]), 1000 * np.linalg.norm(p - pt),
                  math.degrees(math.acos(np.clip(z @ zt, -1, 1))), abs(math.degrees(dy)) if k in NUT else np.nan))
    return np.array(e)

def metrics(pr, Y, P):
    e = errs(pr, Y, P); nut = np.isin(P, NUT)
    s = dict(xy_med=float(np.median(e[:, 0])), xy_p90=float(np.percentile(e[:, 0], 90)), le05=float((e[:, 0] <= .5).mean()),
             ax_med=float(np.median(e[:, 2])), yaw_med=float(np.nanmedian(e[nut, 3])) if nut.any() else -1,
             yaw_le1=float((e[nut, 3] <= 1).mean()) if nut.any() else -1)
    s["summary"] = " ".join(f"{k}={v:.3f}" for k, v in s.items()); return s


class HeldNetDino(nn.Module):
    """DINOv2-L/14 trunk (timm), frozen except the last block + final norm; same spatial head as HeldNet."""
    GRID = (18, 24)
    def __init__(self, pretrained=False, train_blocks=1):
        super().__init__()
        import timm
        self.vit = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=pretrained, num_classes=0,
                                     img_size=(14 * self.GRID[0], 14 * self.GRID[1]))
        for p in self.vit.parameters(): p.requires_grad = False
        self.nfrozen = len(self.vit.blocks) - train_blocks
        for b in self.vit.blocks[self.nfrozen:]:
            for p in b.parameters(): p.requires_grad = True
        for p in self.vit.norm.parameters(): p.requires_grad = True
        D = self.vit.embed_dim
        self.red = nn.Sequential(nn.Conv2d(D, 32, 1), nn.ReLU(True))
        self.emb = nn.Embedding(len(PIDS), 64)
        self.mlp = nn.Sequential(nn.Linear(32 * self.GRID[0] * self.GRID[1] + 64, 512), nn.ReLU(True), nn.Linear(512, 256),
                                 nn.ReLU(True), nn.Linear(256, len(PIDS) * ND * 2))
        self.register_buffer("mu", torch.zeros(len(PIDS), ND)); self.register_buffer("sd", torch.ones(len(PIDS), ND))
    def tokens(self, x):
        v = self.vit; x = F.interpolate(x, size=(14 * self.GRID[0], 14 * self.GRID[1]), mode="bilinear", align_corners=False)
        with torch.no_grad():
            x = v.patch_embed(x); x = v._pos_embed(x); x = v.norm_pre(x)
            for b in v.blocks[:self.nfrozen]: x = b(x)
        x = x.detach()
        for b in v.blocks[self.nfrozen:]: x = b(x)
        x = v.norm(x)[:, v.num_prefix_tokens:]
        return x.transpose(1, 2).reshape(len(x), -1, *self.GRID)
    def forward(self, x, pid):
        f = self.red(self.tokens(x)).flatten(1)
        o = self.mlp(torch.cat([f, self.emb(pid)], 1)).view(-1, len(PIDS), ND * 2)
        return o[torch.arange(len(pid), device=o.device), pid]

def make(arch, pretrained=False):
    return HeldNetDino(pretrained) if arch == "dinol" else HeldNet(pretrained)
