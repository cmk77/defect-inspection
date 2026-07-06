"""
train_unet.py
=============
NEU pseudo-mask 데이터로 U-Net 결함 세그멘테이션 학습.

프로젝트 1 전처리 엔진의 2번째 연결점:
  --use_preproc 플래그로 CLAHE/black-hat 전처리를 '증강 단계'로 입력에 적용.
  ON/OFF 를 바꿔 학습하면 "전처리가 세그멘테이션 성능에 미치는 영향"을
  Dice/IoU 로 정량 비교 가능 (A/B 실험).

데이터: make_pseudo_masks.py 가 만든 <root>/images, <root>/masks

사용:
  # 전처리 증강 ON
  python train_unet.py --root seg_dataset --backbone lightweight \
         --use_preproc --epochs 40 --out runs/with_preproc
  # OFF (대조)
  python train_unet.py --root seg_dataset --backbone lightweight \
         --epochs 40 --out runs/no_preproc
"""

import argparse
import glob
import os
import sys
import random

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

# shared 모듈 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import xray_preprocess as xp
from paths import SEG_DATASET
from unet_model import UNet, DiceBCELoss, dice_iou, count_params


# ---------------------------------------------------------------------------
# 데이터셋
# ---------------------------------------------------------------------------

class DefectSegDataset(Dataset):
    """NEU pseudo-mask 세그멘테이션 데이터셋.

    use_preproc=True 이면 입력에 전처리 엔진(black-hat+CLAHE)을 적용 —
    이것이 '전처리를 증강으로 연결'하는 부분.
    augment=True 이면 flip/회전 등 기본 증강 추가.
    """

    def __init__(self, root, size=192, use_preproc=False, augment=False):
        self.imgs = sorted(glob.glob(os.path.join(root, "images", "*.png")))
        self.root = root
        self.size = size
        self.use_preproc = use_preproc
        self.augment = augment

    def __len__(self):
        return len(self.imgs)

    def _preprocess(self, gray):
        """전처리 엔진을 증강으로 적용 (CLAHE까지)."""
        d = xp.step2_denoise(gray, "median")
        bg, _ = xp.step2b_background_suppress(d, method="blackhat", ksize=21)
        return xp.step3_clahe(bg, clip_limit=2.0)

    def __getitem__(self, i):
        img_path = self.imgs[i]
        stem = os.path.basename(img_path)
        mask_path = os.path.join(self.root, "masks", stem)

        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (self.size, self.size))
        mask = cv2.resize(mask, (self.size, self.size),
                          interpolation=cv2.INTER_NEAREST)

        if self.use_preproc:
            img = self._preprocess(img)

        if self.augment:
            if random.random() < 0.5:
                img, mask = img[:, ::-1], mask[:, ::-1]
            if random.random() < 0.5:
                img, mask = img[::-1, :], mask[::-1, :]
            if random.random() < 0.5:
                k = random.choice([1, 2, 3])
                img = np.rot90(img, k)
                mask = np.rot90(mask, k)

        img = np.ascontiguousarray(img, np.float32) / 255.0
        mask = np.ascontiguousarray((mask > 127).astype(np.float32))
        return (torch.from_numpy(img)[None],     # (1,H,W)
                torch.from_numpy(mask)[None])     # (1,H,W)


# ---------------------------------------------------------------------------
# 학습 / 검증
# ---------------------------------------------------------------------------

def split_loaders(root, size, use_preproc, batch, val_ratio=0.2, seed=0):
    full = DefectSegDataset(root, size, use_preproc, augment=False)
    n = len(full)
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_val = max(1, int(n * val_ratio))
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    train_ds = DefectSegDataset(root, size, use_preproc, augment=True)
    val_ds = DefectSegDataset(root, size, use_preproc, augment=False)
    train_ds.imgs = [full.imgs[i] for i in train_idx]
    val_ds.imgs = [full.imgs[i] for i in val_idx]

    return (DataLoader(train_ds, batch_size=batch, shuffle=True,
                       num_workers=2, drop_last=False),
            DataLoader(val_ds, batch_size=batch, shuffle=False,
                       num_workers=2))


def evaluate(model, loader, device):
    model.eval()
    ds, is_ = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            d, i = dice_iou(logits, y)
            ds.append(d)
            is_.append(i)
    return float(np.mean(ds)), float(np.mean(is_))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=None, help="미지정 시 data/seg_dataset")
    ap.add_argument("--backbone", default="lightweight",
                    choices=["standard", "lightweight"])
    ap.add_argument("--use_preproc", action="store_true")
    ap.add_argument("--size", type=int, default=192)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.root is None:
        args.root = SEG_DATASET
        print(f"[auto] root = {args.root}")

    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_loader, val_loader = split_loaders(
        args.root, args.size, args.use_preproc, args.batch, seed=args.seed)

    model = UNet(in_ch=1, out_ch=1, base=32,
                 backbone=args.backbone).to(device)
    criterion = DiceBCELoss(bce_weight=0.5)
    optim = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, args.epochs)

    print(f"device={device}  backbone={args.backbone}  "
          f"params={count_params(model):,}  use_preproc={args.use_preproc}")
    print(f"train={len(train_loader.dataset)}  "
          f"val={len(val_loader.dataset)}")

    best_iou = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        losses = []
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optim.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optim.step()
            losses.append(loss.item())
        sched.step()

        val_dice, val_iou = evaluate(model, val_loader, device)
        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(model.state_dict(),
                       os.path.join(args.out, "best.pt"))
        if ep % 5 == 0 or ep == 1:
            print(f"ep{ep:>3}  loss={np.mean(losses):.4f}  "
                  f"val_dice={val_dice:.4f}  val_iou={val_iou:.4f}  "
                  f"best_iou={best_iou:.4f}")

    # 결과 기록
    with open(os.path.join(args.out, "result.txt"), "w") as f:
        f.write(f"backbone={args.backbone}\n")
        f.write(f"use_preproc={args.use_preproc}\n")
        f.write(f"best_val_iou={best_iou:.4f}\n")
    print(f"\n[done] best_val_iou={best_iou:.4f} -> {args.out}/best.pt")


if __name__ == "__main__":
    main()
