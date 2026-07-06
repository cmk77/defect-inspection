"""
build_bank.py
=============
PatchCore 메모리뱅크 구축 (정상 이미지만 학습).

데이터 소스 2가지 지원:
  --source neu   : NEU-DET 이미지를 정상으로 간주해 뱅크 구축 (간편, 데이터 이미 있음)
                   * 엄밀히는 NEU에 '정상' 클래스가 없어 결함 이미지로 뱅크를 만드는
                     셈이라 데모/파이프라인 검증용. 정밀 평가는 MVTec 권장.
  --source mvtec : MVTec AD <category>/train/good 의 정상 이미지로 뱅크 구축 (정석)

출력: bank.pt  (memory_bank + score_thresh)

사용:
  python build_bank.py --source neu
  python build_bank.py --source mvtec --category bottle
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
from paths import find_neu_images, MVTEC_ROOT
from patchcore import PatchCore

SIZE = 192


def load_batch(paths, size=SIZE):
    arr = []
    for p in paths:
        im = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        if im is None:
            continue
        im = cv2.resize(im, (size, size)).astype(np.float32) / 255.0
        arr.append(im)
    if not arr:
        return None
    return torch.from_numpy(np.stack(arr))[:, None]


def collect_images(source, category):
    if source == "neu":
        root = find_neu_images("train")
        if root is None:
            raise SystemExit("NEU 이미지를 찾을 수 없습니다.")
        imgs = (glob.glob(os.path.join(root, "**", "*.jpg"), recursive=True) +
                glob.glob(os.path.join(root, "**", "*.png"), recursive=True))
        print(f"[neu] {len(imgs)} images from {root}")
        print("  주의: NEU는 정상 클래스가 없어 데모/검증용 뱅크입니다.")
        return sorted(imgs)
    elif source == "mvtec":
        root = os.path.join(MVTEC_ROOT, category, "train", "good")
        imgs = (glob.glob(os.path.join(root, "*.png")) +
                glob.glob(os.path.join(root, "*.jpg")))
        if not imgs:
            raise SystemExit(f"MVTec 정상 이미지가 없습니다: {root}\n"
                             f"data/mvtec/{category}/train/good/ 확인하세요.")
        print(f"[mvtec:{category}] {len(imgs)} normal images")
        return sorted(imgs)
    raise ValueError(source)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="neu", choices=["neu", "mvtec"])
    ap.add_argument("--category", default="bottle",
                    help="MVTec 카테고리 (source=mvtec일 때)")
    ap.add_argument("--coreset_size", type=int, default=2000,
                    help="메모리뱅크에 남길 대표 패치 수")
    ap.add_argument("--max_patches", type=int, default=120000,
                    help="coreset 입력 패치 상한 (초과 시 랜덤 서브샘플)")
    ap.add_argument("--max_images", type=int, default=200,
                    help="뱅크 구축에 쓸 정상 이미지 수 상한")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default="bank.pt")
    args = ap.parse_args()

    imgs = collect_images(args.source, args.category)
    # 이미지 수 제한 (이상탐지는 정상 수백 장이면 충분)
    if len(imgs) > args.max_images:
        import random
        random.Random(0).shuffle(imgs)
        imgs = imgs[:args.max_images]
        print(f"  이미지 수 제한 → {args.max_images}장 사용")

    loader = [load_batch(imgs[i:i + args.batch])
              for i in range(0, len(imgs), args.batch)]
    loader = [b for b in loader if b is not None]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device = {device}")
    pc = PatchCore(device=device, coreset_size=args.coreset_size,
                   max_patches=args.max_patches)
    pc.fit(loader)
    print(f"memory bank: {tuple(pc.memory_bank.shape)}")

    # 정상셋(학습 일부) 점수 분포로 임계 설정: mean + 3*std
    sample = load_batch(imgs[:min(15, len(imgs))])
    sn, _ = pc.predict(sample)
    thresh = float(sn.mean() + 3 * sn.std())

    torch.save({"memory_bank": pc.memory_bank.cpu(),
                "score_thresh": thresh}, args.out)
    print(f"[saved] {args.out}  (score_thresh={thresh:.3f}, "
          f"sample_mean={sn.mean():.3f})")


if __name__ == "__main__":
    main()
