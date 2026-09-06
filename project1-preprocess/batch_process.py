"""
batch_process.py
================
NEU-DET 전체 6클래스 폴더를 일괄 처리.

각 클래스 폴더의 모든 이미지에 7단계 파이프라인을 적용하고,
XML 정답과 IoU 검증한 뒤 클래스별 통계를 CSV로 집계.
README의 '클래스별 권장 설정'을 자동 적용.

기대 폴더 구조 (NEU-DET train 기준, 유연하게 탐색):
  <root>/
    crazing/         (또는 images/crazing 등)
      *.jpg
    inclusion/
    patches/
    pitted_surface/
    rolled-in_scale/
    scratches/
  <annotations_root>/
    *.xml            (파일명으로 매칭)

사용:
  python batch_process.py --img_root NEU-DET/train/images \
                          --ann_root NEU-DET/train/annotations \
                          --out results --limit 50
"""

import argparse
import csv
import glob
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

# shared 모듈 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import xray_preprocess as xp
from paths import find_neu_images, find_neu_annotations
from project1_demo import parse_voc_xml


# 클래스별 권장 설정 (실측 분석 기반 — README 4절과 동일)
CLASS_CONFIG = {
    "crazing":         dict(bg_method="none",      thresh_method="otsu",     invert=True,  min_area=20),
    "inclusion":       dict(bg_method="blackhat",  thresh_method="otsu",     invert=True,  min_area=20, bg_ksize=21),
    "patches":         dict(bg_method="flatfield", thresh_method="adaptive", invert=True,  min_area=30, bg_ksize=41),
    "pitted_surface":  dict(bg_method="blackhat",  thresh_method="adaptive", invert=True,  min_area=15, bg_ksize=21),
    "rolled-in_scale": dict(bg_method="flatfield", thresh_method="adaptive", invert=True,  min_area=25, bg_ksize=41),
    "scratches":       dict(bg_method="flatfield", thresh_method="otsu",     invert=True,  min_area=20, bg_ksize=51),
}

# 폴더명 정규화 (대소문자/구분자 변형 흡수)
ALIASES = {
    "rolled_in_scale": "rolled-in_scale",
    "rolledinscale": "rolled-in_scale",
    "pitted-surface": "pitted_surface",
}


def normalize_class(name):
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    return key


def find_class_dirs(img_root):
    """img_root 아래에서 클래스 폴더를 탐색. 이미지가 바로 있으면 단일.
    반환: {class_name: [img_path, ...]}
    """
    result = defaultdict(list)
    # 1) 하위 폴더가 클래스명인 경우
    subdirs = [d for d in glob.glob(os.path.join(img_root, "*"))
               if os.path.isdir(d)]
    if subdirs:
        for d in subdirs:
            cls = normalize_class(os.path.basename(d))
            imgs = (glob.glob(os.path.join(d, "*.jpg")) +
                    glob.glob(os.path.join(d, "*.png")) +
                    glob.glob(os.path.join(d, "*.bmp")))
            if imgs:
                result[cls].extend(sorted(imgs))
    # 2) 폴더에 이미지가 평평하게 있고 파일명이 클래스_번호 인 경우
    flat = (glob.glob(os.path.join(img_root, "*.jpg")) +
            glob.glob(os.path.join(img_root, "*.png")))
    for p in flat:
        base = os.path.basename(p)
        cls = normalize_class(base.rsplit("_", 1)[0])
        result[cls].append(p)
    return result


def find_xml(ann_root, img_path):
    """이미지 파일명에 대응하는 XML 경로 탐색."""
    stem = os.path.splitext(os.path.basename(img_path))[0]
    cands = [
        os.path.join(ann_root, stem + ".xml"),
        *glob.glob(os.path.join(ann_root, "**", stem + ".xml"),
                   recursive=True),
    ]
    for c in cands:
        if os.path.exists(c):
            return c
    return None


def process_one(img_path, xml_path, cfg):
    """이미지 1장 처리 → (n_gt, n_det, n_matched, mean_iou)."""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    _, dets = xp.run_pipeline(img, denoise_method="median", **cfg)

    if xml_path is None:
        return (0, len(dets), 0, 0.0)

    gt = parse_voc_xml(xml_path)
    gt_xywh = [(x, y, w, h) for (x, y, w, h, _) in gt]
    matches, gt_best = xp.match_detections(dets, gt_xywh)
    mean_iou = float(np.mean(gt_best)) if gt_best else 0.0
    return (len(gt_xywh), len(dets), len(matches), mean_iou)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img_root", default=None, help="미지정 시 NEU 자동 탐색")
    ap.add_argument("--ann_root", default=None, help="미지정 시 NEU 자동 탐색")
    ap.add_argument("--out", default="output/batch_results",
                    help="CSV 출력 디렉토리. 기본은 gitignore 대상인 output/ 아래")
    ap.add_argument("--limit", type=int, default=0,
                    help="클래스당 최대 처리 이미지 수 (0=전체)")
    args = ap.parse_args()

    # 경로 미지정 시 NEU 데이터 자동 탐색
    if args.img_root is None:
        args.img_root = find_neu_images("train")
        print(f"[auto] img_root = {args.img_root}")
    if args.ann_root is None:
        args.ann_root = find_neu_annotations("train")
        print(f"[auto] ann_root = {args.ann_root}")
    if args.img_root is None:
        raise SystemExit("NEU 이미지를 찾을 수 없습니다. data/NEU-DET 확인하세요.")

    os.makedirs(args.out, exist_ok=True)
    class_dirs = find_class_dirs(args.img_root)
    if not class_dirs:
        raise SystemExit(f"이미지를 찾지 못함: {args.img_root}")

    rows = []
    summary = []
    print(f"{'class':<18}{'imgs':>6}{'GT':>7}{'Det':>7}"
          f"{'Match':>7}{'Recall':>8}{'mIoU':>8}")
    print("-" * 62)

    for cls in sorted(class_dirs.keys()):
        cfg = CLASS_CONFIG.get(cls)
        if cfg is None:
            print(f"  [skip] 알 수 없는 클래스: {cls}")
            continue
        imgs = class_dirs[cls]
        if args.limit:
            imgs = imgs[:args.limit]

        tot_gt = tot_det = tot_match = 0
        ious = []
        for p in imgs:
            xmlp = find_xml(args.ann_root, p)
            r = process_one(p, xmlp, cfg)
            if r is None:
                continue
            n_gt, n_det, n_match, miou = r
            tot_gt += n_gt
            tot_det += n_det
            tot_match += n_match
            ious.append(miou)
            rows.append([cls, os.path.basename(p),
                         n_gt, n_det, n_match, f"{miou:.3f}"])

        recall = (tot_match / tot_gt * 100) if tot_gt else 0.0
        miou_cls = float(np.mean(ious)) if ious else 0.0
        summary.append([cls, len(imgs), tot_gt, tot_det,
                        tot_match, f"{recall:.1f}", f"{miou_cls:.3f}"])
        print(f"{cls:<18}{len(imgs):>6}{tot_gt:>7}{tot_det:>7}"
              f"{tot_match:>7}{recall:>7.1f}%{miou_cls:>8.3f}")

    # CSV 저장
    detail_csv = os.path.join(args.out, "per_image.csv")
    with open(detail_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "file", "gt", "det", "matched", "mean_iou"])
        w.writerows(rows)

    summary_csv = os.path.join(args.out, "per_class_summary.csv")
    with open(summary_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["class", "imgs", "gt_total", "det_total",
                    "matched", "recall_%", "mean_iou"])
        w.writerows(summary)

    print("-" * 62)
    print(f"[saved] {detail_csv}")
    print(f"[saved] {summary_csv}")


if __name__ == "__main__":
    main()
