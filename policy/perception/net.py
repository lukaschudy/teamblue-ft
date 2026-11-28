import math
"""Multi-head UNet (ResNet34 / ResNet50 / ConvNeXt-T encoder): semantic seg + keypoint heatmaps + sub-pixel offsets + keypoint world-z (stride 2)."""
import torch, torch.nn as nn, torch.nn.functional as F, torchvision
from .kpdefs import NCLS, NKP, ZCH, PART_IDS
NPART = len(PART_IDS)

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
    def __init__(self, pretrained=False, in_ch=3, cc=False, backbone="r34"):
        super().__init__()
        self.in_ch = in_ch; self.backbone = backbone
        if backbone in ("r34", "r50"):
            r = getattr(torchvision.models, {"r34": "resnet34", "r50": "resnet50"}[backbone])(weights="IMAGENET1K_V1" if pretrained else None)
            if in_ch > 3:  # extra geometry channel(s); RGB filters keep their pretrained weights
                c = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
                with torch.no_grad(): c.weight.zero_(); c.weight[:, :3] = r.conv1.weight
                r.conv1 = c
            self.stem = nn.Sequential(r.conv1, r.bn1, r.relu)  # /2, 64
            self.pool = r.maxpool
            self.l1, self.l2, self.l3, self.l4 = r.layer1, r.layer2, r.layer3, r.layer4  # /4 /8 /16 /32
            C = (64, 64, 128, 256, 512) if backbone == "r34" else (64, 256, 512, 1024, 2048)
        elif backbone == "cnxt":  # ConvNeXt-Tiny encoder (/4 96, /8 192, /16 384, /32 768) + light /2 conv stem for the finest skip
            m = torchvision.models.convnext_tiny(weights="IMAGENET1K_V1" if pretrained else None).features
            if in_ch > 3:
                c0 = m[0][0]; c = nn.Conv2d(in_ch, c0.out_channels, 4, 4)
                with torch.no_grad(): c.weight.zero_(); c.weight[:, :3] = c0.weight; c.bias.copy_(c0.bias)
                m[0][0] = c
            self.cx = m
            self.stem = nn.Sequential(nn.Conv2d(in_ch, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
                                      nn.Conv2d(64, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
            C = (64, 96, 192, 384, 768)
        elif backbone in ("dino", "dinob", "dinol"):  # DINOv2 ViT-S/B/L 14 (timm); multi-scale maps from 4 intermediate blocks + light /2 conv stem
            import timm
            v = timm.create_model({"dino": "vit_small", "dinob": "vit_base", "dinol": "vit_large"}[backbone] + "_patch14_dinov2.lvd142m", pretrained=pretrained, dynamic_img_size=True, dynamic_img_pad=True, num_classes=0)
            if in_ch > 3:
                p = v.patch_embed.proj; c = nn.Conv2d(in_ch, p.out_channels, p.kernel_size, p.stride)
                with torch.no_grad(): c.weight.zero_(); c.weight[:, :3] = p.weight; c.bias.copy_(p.bias)
                v.patch_embed.proj = c
            self.vit = v; D = v.embed_dim
            self.stem = nn.Sequential(nn.Conv2d(in_ch, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True),
                                      nn.Conv2d(64, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(True))
            C = (64, 96, 192, 384, 768)
            self.proj = nn.ModuleList([nn.Sequential(nn.Conv2d(D, c, 3, padding=1, bias=False), nn.BatchNorm2d(c), nn.ReLU(True)) for c in C[1:]])
        else: raise ValueError(backbone)
        self.u3 = Up(C[4], C[3], 256); self.u2 = Up(256, C[2], 128); self.u1 = Up(128, C[1], 96); self.u0 = Up(96, C[0], 64)
        self.seg = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, NCLS, 1))
        self.hm = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, NKP, 1))
        self.reg = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, 2 * NKP + NZ, 1))
        self.hm[-1].bias.data.fill_(-4.0)
        self.has_cc = cc  # per-instance identity logits at part-origin keypoints (robust to piles / overlap)
        if cc: self.cc = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(True), nn.Conv2d(64, NPART, 1))
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):  # x: B,3(+1),384,640; RGB in [0,1], optional geometry channel (kpdefs.geom_channel)
        x = torch.cat([(x[:, :3] - self.mean) / self.std, x[:, 3:]], 1) if self.in_ch > 3 else (x - self.mean) / self.std
        s0 = self.stem(x)
        if self.backbone == "cnxt":
            m = self.cx; s1 = m[1](m[0](x)); s2 = m[3](m[2](s1)); s3 = m[5](m[4](s2)); s4 = m[7](m[6](s3))
        elif self.backbone.startswith("dino"):
            L = len(self.vit.blocks); fs = self.vit.get_intermediate_layers(x, n=[L // 4 - 1, L // 2 - 1, 3 * L // 4 - 1, L - 1], reshape=True)
            H, W = x.shape[-2:]
            s1, s2, s3, s4 = [pj(F.interpolate(f, size=(H // k, W // k), mode="bilinear", align_corners=False)) for pj, f, k in zip(self.proj, fs, (4, 8, 16, 32))]
        else: s1 = self.l1(self.pool(s0)); s2 = self.l2(s1); s3 = self.l3(s2); s4 = self.l4(s3)
        d = self.u0(self.u1(self.u2(self.u3(s4, s3), s2), s1), s0)  # /2
        r = self.reg(d)
        o = (self.seg(d), self.hm(d), r[:, :2 * NKP], r[:, 2 * NKP:])
        return o + (self.cc(d),) if self.has_cc else o

def expand_state(sd, in_ch=4):
    """Load a 3-channel checkpoint into an in_ch net (zero weights for the new channels)."""
    w = sd["stem.0.weight"]
    if w.shape[1] < in_ch: sd = dict(sd); sd["stem.0.weight"] = torch.cat([w, w.new_zeros(w.shape[0], in_ch - w.shape[1], *w.shape[2:])], 1)
    return sd

def backbone_of(sd):
    return {384: "dino", 768: "dinob", 1024: "dinol"}[sd["vit.patch_embed.proj.weight"].shape[0]] if "vit.patch_embed.proj.weight" in sd else "cnxt" if "cx.0.0.weight" in sd else "r50" if "l1.0.conv3.weight" in sd else "r34"


class LoRALinear(nn.Module):
    def __init__(self, base, r=16, alpha=16):
        super().__init__()
        self.base = base; self.scale = alpha / r
        for p in base.parameters(): p.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, r))
    def forward(self, x):
        return self.base(x) + (x @ self.lora_A.t() @ self.lora_B.t()) * self.scale


def lora_apply(net, r=16):
    """Freeze the ViT (except patch embed) and add LoRA adapters to attn.qkv/proj and mlp.fc1/fc2."""
    for p in net.vit.parameters(): p.requires_grad_(False)
    for p in net.vit.patch_embed.parameters(): p.requires_grad_(True)
    for b in net.vit.blocks:
        b.attn.qkv, b.attn.proj = LoRALinear(b.attn.qkv, r, r), LoRALinear(b.attn.proj, r, r)
        b.mlp.fc1, b.mlp.fc2 = LoRALinear(b.mlp.fc1, r, r), LoRALinear(b.mlp.fc2, r, r)
    return net


def lora_merged_sd(net):
    """State dict with LoRA merged into the base weights, loadable by a plain Net."""
    sd = {}
    for k, v in net.state_dict().items():
        if ".lora_" in k: continue
        if ".base." in k:
            pre = k[:k.index(".base.")]; k2 = k.replace(".base.", ".")
            if k.endswith("weight"):
                A, B = net.state_dict()[pre + ".lora_A"], net.state_dict()[pre + ".lora_B"]
                m = net.get_submodule(pre); v = v + (B.float() @ A.float()).to(v.dtype) * m.scale
            sd[k2] = v
        else: sd[k] = v
    return sd
