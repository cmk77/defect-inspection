"""
project1_demo.py
=================
NEU-DET 강판 결함 7단계 영상처리 파이프라인 데모 + contour 검출 정량검증.

기능:
  1) NEU 이미지 1장에 7단계 전처리 순차 적용 → 단계별 그리드 시각화
  2) 7단계 contour 검출 박스 vs XML 정답 박스를 겹쳐 시각화 + IoU 평가
  3) inclusion(메인, 국소 저대비 결함) / crazing(대조군, 고텍스처) 비교 가능

사용 예:
  python project1_demo.py --image inclusion_1.jpg --xml inclusion_1.xml --invert
  python project1_demo.py --image crazing_1.jpg   --xml crazing_1.xml   --invert

  # 폴더 일괄(각 클래스 폴더 안 images/ 가정)도 batch_folder()로 확장 가능
"""

import argparse
import os
import sys
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import matplotlib.pyplot as plt

# shared 모듈 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import xray_preprocess as xp
from paths import find_neu_images, find_neu_annotations


# ---------------------------------------------------------------------------
# XML(PASCAL VOC) 정답 파싱
# ---------------------------------------------------------------------------

def _ensure_dir(path):
    """저장 경로의 상위 디렉토리를 만든다(out_prefix에 디렉토리가 포함된 경우)."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def parse_voc_xml(xml_path):
    """NEU-DET XML에서 결함 박스 추출. 반환: [(x, y, w, h, label), ...]"""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    boxes = []
    for obj in root.findall("object"):
        label = obj.findtext("name", default="defect")
        bb = obj.find("bndbox")
        xmin = int(bb.findtext("xmin"))
        ymin = int(bb.findtext("ymin"))
        xmax = int(bb.findtext("xmax"))
        ymax = int(bb.findtext("ymax"))
        boxes.append((xmin, ymin, xmax - xmin, ymax - ymin, label))
    return boxes


# ---------------------------------------------------------------------------
# 시각화 1: 7단계 그리드
# ---------------------------------------------------------------------------

def visualize_stages(original, stages, title, save_path):
    """원본 + 6개 중간단계를 2x4 그리드로."""
    panels = [("0_original", original)] + list(stages.items())
    n = len(panels)
    cols = 4
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(16, 4 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, (name, im) in zip(axes, panels):
        ax.imshow(im, cmap="gray")
        ax.set_title(name, fontsize=12)
        ax.axis("off")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout()
    _ensure_dir(save_path)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {save_path}")


# ---------------------------------------------------------------------------
# 시각화 2: 검출 박스 vs 정답 박스 + IoU
# ---------------------------------------------------------------------------

def visualize_detection(original, detections, gt_boxes, gt_best,
                        title, save_path):
    """원본 위에 정답(녹색)·검출(빨강) 박스 오버레이, IoU 표기."""
    vis = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)

    # 정답 박스: 녹색
    for (x, y, w, h, label) in gt_boxes:
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 200, 0), 2)

    # 검출 박스: 빨강
    for d in detections:
        x, y, w, h = d["bbox"]
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 1)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.imshow(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB))
    mean_iou = float(np.mean(gt_best)) if gt_best else 0.0
    recall_iou05 = (np.mean([v >= 0.5 for v in gt_best]) * 100
                    if gt_best else 0.0)
    ax.set_title(
        f"{title}\n"
        f"GT(green)={len(gt_boxes)}  Detected(red)={len(detections)}  "
        f"mean best-IoU={mean_iou:.3f}  recall@0.5={recall_iou05:.0f}%",
        fontsize=12)
    ax.axis("off")
    fig.tight_layout()
    _ensure_dir(save_path)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {save_path}")
    return mean_iou


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="미지정 시 NEU에서 자동 탐색")
    ap.add_argument("--xml", default=None, help="미지정 시 이미지명으로 자동 탐색")
    ap.add_argument("--denoise", default="median",
                    choices=["median", "gaussian"])
    ap.add_argument("--bg", default="blackhat",
                    choices=["blackhat", "flatfield", "none"],
                    help="배경 불균일 억제 방식")
    ap.add_argument("--bg_ksize", type=int, default=21)
    ap.add_argument("--thresh", default="otsu",
                    choices=["otsu", "adaptive"])
    ap.add_argument("--invert", action="store_true",
                    help="결함이 배경보다 어두울 때(개재물/기공) 지정")
    ap.add_argument("--clahe_clip", type=float, default=3.0)
    ap.add_argument("--min_area", type=int, default=15)
    ap.add_argument("--out_prefix", default="output/out",
                    help="산출물 경로 접두사. 기본은 gitignore 대상인 output/ 아래")
    args = ap.parse_args()

    # --image/--xml 미지정 시 NEU 데이터에서 자동 탐색 (inclusion 기본)
    if args.image is None:
        img_root = find_neu_images("train")
        if img_root is None:
            raise SystemExit("NEU 이미지를 찾을 수 없습니다. data/NEU-DET 확인하세요.")
        import glob
        cand = glob.glob(os.path.join(img_root, "**", "inclusion_1.jpg"), recursive=True)
        if not cand:
            cand = glob.glob(os.path.join(img_root, "**", "*.jpg"), recursive=True)
        if not cand:
            raise SystemExit(f"이미지가 없습니다: {img_root}")
        args.image = cand[0]
        print(f"[auto] image = {args.image}")
    if args.xml is None:
        ann_root = find_neu_annotations("train")
        stem = os.path.splitext(os.path.basename(args.image))[0]
        import glob
        cand = glob.glob(os.path.join(ann_root, "**", stem + ".xml"), recursive=True) if ann_root else []
        if cand:
            args.xml = cand[0]
            print(f"[auto] xml = {args.xml}")
        else:
            raise SystemExit(f"{stem}.xml 을 찾을 수 없습니다. --xml 로 직접 지정하세요.")

    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(args.image)

    # 7단계 파이프라인
    stages, detections = xp.run_pipeline(
        img,
        denoise_method=args.denoise,
        bg_method=args.bg,
        bg_ksize=args.bg_ksize,
        thresh_method=args.thresh,
        invert=args.invert,
        clahe_clip=args.clahe_clip,
        min_area=args.min_area,
    )

    # 정답 파싱
    gt_full = parse_voc_xml(args.xml)
    gt_boxes_xywh = [(x, y, w, h) for (x, y, w, h, _) in gt_full]

    # IoU 매칭
    matches, gt_best = xp.match_detections(detections, gt_boxes_xywh)

    cls = gt_full[0][4] if gt_full else "defect"
    # 시각화
    visualize_stages(
        img, stages,
        title=f"7-Stage Preprocessing — {cls} ({args.image})",
        save_path=f"{args.out_prefix}_stages.png")

    mean_iou = visualize_detection(
        img, detections, gt_full, gt_best,
        title=f"Contour Detection vs GT — {cls}",
        save_path=f"{args.out_prefix}_detection.png")

    # 콘솔 리포트
    print("\n" + "=" * 55)
    print(f" CLASS         : {cls}")
    print(f" GT boxes      : {len(gt_boxes_xywh)}")
    print(f" Detected boxes: {len(detections)}")
    print(f" Matched pairs : {len(matches)}")
    print(f" Mean best-IoU : {mean_iou:.3f}")
    print("=" * 55)
    for i, d in enumerate(detections):
        print(f"  det#{i}: bbox={d['bbox']} "
              f"area={d['area']:.0f} perim={d['perimeter']:.0f}")


if __name__ == "__main__":
    main()
