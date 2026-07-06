"""
make_pseudo_masks.py
====================
NEU-DET는 픽셀 마스크가 없고 바운딩 박스(XML)만 제공.
→ 프로젝트 1의 전처리 엔진으로 박스 '안'에서 결함 픽셀을 추출해
  pixel-level pseudo-mask 를 생성. 이것이 U-Net(프로젝트 2)의 학습 라벨.

이 모듈이 프로젝트 1 → 2 의 연결 고리:
  전처리 엔진(xray_preprocess)이 단순 검사를 넘어 '라벨 생성기'로 재사용됨.

생성 규칙:
  - 각 GT 박스 영역에서 black-hat + Otsu 로 결함 픽셀 후보 추출
  - 박스 밖은 0 (배경)
  - 박스 안에서 추출 실패 시(픽셀 0개) 박스 전체를 마스크로 fallback
    (weak label — 최소한 박스 단위 supervision 보장)

출력:
  <out>/images/<cls>_<n>.png   (전처리 적용된 입력, 선택)
  <out>/masks/<cls>_<n>.png    (0/255 이진 마스크)
"""

import argparse
import glob
import os
import sys

import cv2
import numpy as np

# shared 모듈 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
# 프로젝트1 폴더의 모듈도 경로 추가 (find_class_dirs 등 재사용)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "project1-preprocess"))
import xray_preprocess as xp
from paths import find_neu_images, find_neu_annotations, SEG_DATASET
from project1_demo import parse_voc_xml
from batch_process import (find_class_dirs, find_xml,
                           CLASS_CONFIG, normalize_class)


def mask_from_boxes(img, gt_boxes, cfg, dilate=1):
    """박스 안에서 결함 픽셀을 추출해 마스크 생성.

    Parameters
    ----------
    img : grayscale image
    gt_boxes : [(x, y, w, h), ...]
    cfg : 클래스별 전처리 설정
    Returns
    -------
    mask : uint8 (0/255), 입력과 동일 크기
    """
    H, W = img.shape
    mask = np.zeros((H, W), np.uint8)

    for (x, y, w, h) in gt_boxes:
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            continue
        roi = img[y0:y1, x0:x1]

        # ROI에 전처리 엔진 적용 → 이진 마스크(5단계 morphology 결과)
        stages, _ = xp.run_pipeline(roi, denoise_method="median", **cfg)
        roi_bin = stages["5_morphology"]

        if roi_bin.sum() == 0:
            # 추출 실패 → 박스 전체 fallback (weak label)
            roi_bin = np.full_like(roi, 255)

        mask[y0:y1, x0:x1] = np.maximum(mask[y0:y1, x0:x1], roi_bin)

    if dilate > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        mask = cv2.dilate(mask, k, iterations=dilate)
    return mask


def enhanced_input(img, cfg):
    """U-Net 입력용으로 CLAHE까지 적용한 영상(선택적 사용)."""
    g = xp.step1_grayscale(img)
    d = xp.step2_denoise(g, "median")
    bg, _ = xp.step2b_background_suppress(
        d, method=cfg.get("bg_method", "none"),
        ksize=cfg.get("bg_ksize", 21))
    return xp.step3_clahe(bg, clip_limit=cfg.get("clahe_clip", 2.0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", default=None)
    ap.add_argument("--ann_root", default=None)
    ap.add_argument("--out", default=None, help="미지정 시 data/seg_dataset")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save_enhanced", action="store_true",
                    help="CLAHE 적용 입력도 저장")
    args = ap.parse_args()

    if args.img_root is None:
        args.img_root = find_neu_images("train")
        print(f"[auto] img_root = {args.img_root}")
    if args.ann_root is None:
        args.ann_root = find_neu_annotations("train")
        print(f"[auto] ann_root = {args.ann_root}")
    if args.out is None:
        args.out = SEG_DATASET
        print(f"[auto] out = {args.out}")

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(args.out, "masks"), exist_ok=True)

    class_dirs = find_class_dirs(args.img_root)
    n_total = 0
    n_pos = 0   # 결함 픽셀이 있는 마스크 수

    for cls in sorted(class_dirs.keys()):
        cfg = CLASS_CONFIG.get(cls)
        if cfg is None:
            continue
        imgs = class_dirs[cls]
        if args.limit:
            imgs = imgs[:args.limit]

        for p in imgs:
            xmlp = find_xml(args.ann_root, p)
            if xmlp is None:
                continue
            img = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            gt = parse_voc_xml(xmlp)
            gt_xywh = [(x, y, w, h) for (x, y, w, h, _) in gt]
            mask = mask_from_boxes(img, gt_xywh, cfg)

            stem = os.path.splitext(os.path.basename(p))[0]
            if args.save_enhanced:
                enh = enhanced_input(img, cfg)
                cv2.imwrite(os.path.join(args.out, "images",
                                         stem + ".png"), enh)
            else:
                cv2.imwrite(os.path.join(args.out, "images",
                                         stem + ".png"), img)
            cv2.imwrite(os.path.join(args.out, "masks",
                                     stem + ".png"), mask)
            n_total += 1
            if mask.sum() > 0:
                n_pos += 1

    print(f"[done] {n_total} pairs saved to {args.out}/")
    print(f"       마스크에 결함 픽셀 있는 비율: {n_pos}/{n_total}")
    print(f"       images/ , masks/ 폴더 확인")


if __name__ == "__main__":
    main()
