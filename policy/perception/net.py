"""Multi-head UNet (ResNet34 encoder): semantic seg + keypoint heatmaps + sub-pixel offsets + keypoint world-z (stride 2)."""
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
from .kpdefs import NCLS, NKP, ZCH

H_IN, W_IN = 384, 640  # 360 padded to 384
NZ = len(ZCH)

class Up(nn.Module):
    def __init__(self, cin, cskip, cout):
        super().__init__()
        self.c = nn.Sequential(nn.Conv2d(cin + cskip, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True),
                               nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(True))
    def forward(self, x, s):
        x = F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)
        return self.c(torch.cat([x, s], 1))

class Net(nn.Module):
    def __init__(self, pretrained=False):
        super().__init__()
        r = torchvision.models.resnet34(weights="IMAGENET1K_V1" if pretrained else None)
        self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
        self.pool = r.maxpool
        self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 64, /8 128, /16 256, /32 512
        self.u3 = Up(512, 256, 256); self.u2 = Up(256, 128, 128); self.u1 = Up(128, 64, 96); self.u0 = Up(96, 64, 64)
        self.seg = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, NCLS, 1))
        self.hm = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, NKP, 1))
        self.reg = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 2 * NKP + NZ, 1))
        self.hm[-1].bias.data.fill_(-4.0)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: B,3,384,640 float in [0,1]
        x = (x - self.mean) / self.std
        s0 = self.stem(x); s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        d = self.u0(self.u1(self.u2(self.u3(s4, s3), s2), s1), s0)  # /2
        r = self.reg(d)
        return self.seg(d), self.hm(d), r[:, :2 * NKP], r[:, 2 * NKP:]
