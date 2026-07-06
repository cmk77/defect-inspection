"""
unet_model.py
=============
결함 세그멘테이션용 U-Net (PyTorch).

두 가지 백본:
  - 'standard' : 일반 double-conv U-Net
  - 'lightweight' : depthwise-separable conv 기반 경량화
       (3D HPE 프로젝트의 MobileNet 백본 경량화 경험을 검사 도메인에 재현)

입력: 1채널 그레이스케일, 출력: 1채널 결함 확률맵.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 빌딩 블록
# ---------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """(Conv -> BN -> ReLU) x2  — standard U-Net 블록."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class DSConv(nn.Module):
    """Depthwise-separable conv — 경량화 백본 블록 (MobileNet 계열)."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            # depthwise
            nn.Conv2d(in_ch, in_ch, 3, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            # pointwise
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------------------
# U-Net
# ---------------------------------------------------------------------------

class UNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32, backbone="standard"):
        super().__init__()
        Block = DoubleConv if backbone == "standard" else DSConv

        self.enc1 = Block(in_ch, base)
        self.enc2 = Block(base, base * 2)
        self.enc3 = Block(base * 2, base * 4)
        self.enc4 = Block(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = Block(base * 8, base * 16)

        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, 2, stride=2)
        self.dec4 = Block(base * 16, base * 8)
        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, 2, stride=2)
        self.dec3 = Block(base * 8, base * 4)
        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, 2, stride=2)
        self.dec2 = Block(base * 4, base * 2)
        self.up1 = nn.ConvTranspose2d(base * 2, base, 2, stride=2)
        self.dec1 = Block(base * 2, base)

        self.head = nn.Conv2d(base, out_ch, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)   # logits (손실에서 sigmoid)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------------------
# 손실: Dice + BCE
# ---------------------------------------------------------------------------

class DiceBCELoss(nn.Module):
    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.bce_weight = bce_weight

    def forward(self, logits, target):
        bce = self.bce(logits, target)
        probs = torch.sigmoid(logits)
        num = 2 * (probs * target).sum(dim=(2, 3)) + 1
        den = (probs + target).sum(dim=(2, 3)) + 1
        dice = 1 - (num / den).mean()
        return self.bce_weight * bce + (1 - self.bce_weight) * dice


# ---------------------------------------------------------------------------
# 지표
# ---------------------------------------------------------------------------

@torch.no_grad()
def dice_iou(logits, target, thresh=0.5):
    probs = torch.sigmoid(logits)
    pred = (probs > thresh).float()
    inter = (pred * target).sum(dim=(2, 3))
    union = (pred + target).clamp(0, 1).sum(dim=(2, 3))
    dice = (2 * inter + 1) / (pred.sum(dim=(2, 3)) +
                              target.sum(dim=(2, 3)) + 1)
    iou = (inter + 1) / (union + 1)
    return dice.mean().item(), iou.mean().item()


if __name__ == "__main__":
    # 구조 검증 (CPU)
    for bb in ["standard", "lightweight"]:
        m = UNet(backbone=bb, base=32)
        x = torch.randn(2, 1, 192, 192)
        y = m(x)
        print(f"{bb:<12} params={count_params(m):>10,}  "
              f"in={tuple(x.shape)} out={tuple(y.shape)}")
