"""
integrated_pipeline.py
======================
P1 + P2 + P3 통합 end-to-end 산업 검사 파이프라인.

흐름:
  입력 이미지
    │
    ├─[P1] 전처리 엔진 (xray_preprocess)
    │      → 룰 기반 결함 후보 박스 (빠른 1차 스크리닝)
    │
    ├─[P2] U-Net 세그멘테이션 (선택, 가중치 있으면)
    │      → 픽셀 단위 결함 마스크 + 결함 면적
    │
    ├─[P3] PatchCore 이상탐지 (정상학습 기반)
    │      → 이미지 이상점수 + 이상 히트맵
    │
    └─[판정] 세 신호를 종합 → PASS / FAIL + 근거

세 검사기를 독립이 아닌 '합의(ensemble)'로 결합:
  - P1: 빠르지만 텍스처 결함에 약함 (1차 필터)
  - P2: 정밀 픽셀 분할 (면적 정량화)
  - P3: 정상학습 기반, 미지의 결함도 탐지 (안전망)

사용:
  python integrated_pipeline.py --image test.png \
         --unet runs/with_preproc/best.pt \
         --patchcore_bank bank.pt \
         --out report.png
"""

import argparse
import os
import sys

import cv2
import numpy as np
import torch

# shared 모듈 경로 추가
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
# 프로젝트1/2 모듈 경로 (project1_demo, unet_model 재사용)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "project1-preprocess"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "project2-segmentation"))
import xray_preprocess as xp


# ---------------------------------------------------------------------------
# 판정 임계값 (실데이터로 캘리브레이션 필요 — 여기선 기본값)
# ---------------------------------------------------------------------------

DEFAULT_THRESHOLDS = {
    "p1_min_defect_area": 50,     # P1 룰 검출 면적 합 임계
    "p2_min_mask_ratio": 0.005,   # P2 결함 픽셀 비율 임계
    "p3_anomaly_score": None,     # P3 점수 임계 (None이면 정상셋 통계로 설정)
    "votes_to_fail": 2,           # 몇 개 검사기가 결함이라 해야 FAIL인지
}


# ---------------------------------------------------------------------------
# P1: 룰 기반 스크리닝
# ---------------------------------------------------------------------------

def run_p1(img, cfg=None):
    cfg = cfg or dict(bg_method="blackhat", thresh_method="otsu",
                      invert=True, min_area=20, bg_ksize=21)
    stages, dets = xp.run_pipeline(img, denoise_method="median", **cfg)
    total_area = sum(d["area"] for d in dets)
    return {
        "detections": dets,
        "total_area": total_area,
        "binary": stages["5_morphology"],
    }


# ---------------------------------------------------------------------------
# P2: U-Net 세그멘테이션 (가중치 있을 때만)
# ---------------------------------------------------------------------------

def run_p2(img, unet_path, backbone="lightweight", size=192,
           device="cpu"):
    if unet_path is None or not os.path.exists(unet_path):
        return None
    from unet_model import UNet
    model = UNet(in_ch=1, out_ch=1, base=32, backbone=backbone).to(device)
    model.load_state_dict(torch.load(unet_path, map_location=device))
    model.eval()

    im = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
    t = torch.from_numpy(im)[None, None].to(device)
    with torch.no_grad():
        prob = torch.sigmoid(model(t))[0, 0].cpu().numpy()
    mask = (prob > 0.5).astype(np.uint8)
    mask_full = cv2.resize(mask, img.shape[::-1],
                           interpolation=cv2.INTER_NEAREST)
    ratio = float(mask.mean())
    return {"mask": mask_full, "prob": prob, "defect_ratio": ratio}


# ---------------------------------------------------------------------------
# P3: PatchCore 이상탐지 (메모리뱅크 있을 때만)
# ---------------------------------------------------------------------------

def run_p3(img, bank_path, size=192, device="cpu", score_thresh=None):
    if bank_path is None or not os.path.exists(bank_path):
        return None
    from patchcore import PatchCore
    pc = PatchCore(device=device)
    ckpt = torch.load(bank_path, map_location=device)
    pc.memory_bank = ckpt["memory_bank"].to(device)
    if score_thresh is None:
        score_thresh = ckpt.get("score_thresh", None)

    im = cv2.resize(img, (size, size)).astype(np.float32) / 255.0
    t = torch.from_numpy(im)[None, None]
    score, amap = pc.predict(t)
    amap = amap[0, 0].numpy()
    amap_full = cv2.resize(amap, img.shape[::-1])
    return {
        "score": float(score.item()),
        "amap": amap_full,
        "score_thresh": score_thresh,
    }


# ---------------------------------------------------------------------------
# 종합 판정
# ---------------------------------------------------------------------------

def decide(p1, p2, p3, th=None):
    th = th or DEFAULT_THRESHOLDS
    votes = []
    reasons = []
    reasons_en = []

    # P1 투표
    if p1 is not None:
        fail = p1["total_area"] >= th["p1_min_defect_area"]
        votes.append(fail)
        tag = 'FAIL' if fail else 'pass'
        reasons.append(f"P1(룰): 결함면적합={p1['total_area']:.0f} ({tag})")
        reasons_en.append(f"P1(rule): area={p1['total_area']:.0f} ({tag})")

    # P2 투표
    if p2 is not None:
        fail = p2["defect_ratio"] >= th["p2_min_mask_ratio"]
        votes.append(fail)
        tag = 'FAIL' if fail else 'pass'
        reasons.append(
            f"P2(U-Net): 결함픽셀비율={p2['defect_ratio']*100:.2f}% ({tag})")
        reasons_en.append(
            f"P2(U-Net): defect={p2['defect_ratio']*100:.2f}% ({tag})")

    # P3 투표
    if p3 is not None and p3["score_thresh"] is not None:
        fail = p3["score"] >= p3["score_thresh"]
        votes.append(fail)
        tag = 'FAIL' if fail else 'pass'
        reasons.append(
            f"P3(이상탐지): 점수={p3['score']:.3f} "
            f"임계={p3['score_thresh']:.3f} ({tag})")
        reasons_en.append(
            f"P3(anomaly): score={p3['score']:.3f} "
            f"th={p3['score_thresh']:.3f} ({tag})")
    elif p3 is not None:
        reasons.append(
            f"P3(이상탐지): 점수={p3['score']:.3f} (임계 미설정—투표 제외)")
        reasons_en.append(
            f"P3(anomaly): score={p3['score']:.3f} (no threshold)")

    n_fail = sum(votes)
    verdict = "FAIL" if n_fail >= th["votes_to_fail"] else "PASS"
    return verdict, n_fail, len(votes), reasons, reasons_en


# ---------------------------------------------------------------------------
# 리포트 시각화
# ---------------------------------------------------------------------------

def make_report(img, p1, p2, p3, verdict, reasons_en, save_path):
    import matplotlib.pyplot as plt
    panels = [("input", img, "gray")]

    # P1 오버레이
    vis1 = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if p1:
        for d in p1["detections"]:
            x, y, w, h = d["bbox"]
            cv2.rectangle(vis1, (x, y), (x + w, y + h), (0, 0, 255), 1)
    panels.append(("P1: rule boxes",
                   cv2.cvtColor(vis1, cv2.COLOR_BGR2RGB), None))

    # P2 마스크
    if p2:
        ov = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        ov[p2["mask"] > 0] = [255, 0, 0]
        panels.append(("P2: segmentation",
                       cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), None))

    # P3 히트맵
    if p3:
        amap = p3["amap"]
        amap_n = (amap - amap.min()) / (np.ptp(amap) + 1e-8)
        panels.append(("P3: anomaly heatmap", amap_n, "jet"))

    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 4.6))
    if n == 1:
        axes = [axes]
    for ax, (title, im, cmap) in zip(axes, panels):
        ax.imshow(im, cmap=cmap)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    color = "red" if verdict == "FAIL" else "green"
    fig.suptitle(f"VERDICT: {verdict}", fontsize=16,
                 fontweight="bold", color=color)
    fig.text(0.5, 0.01, "  |  ".join(reasons_en),
             ha="center", fontsize=9)
    fig.tight_layout(rect=[0, 0.04, 1, 0.94])
    parent = os.path.dirname(save_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    fig.savefig(save_path, dpi=110, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {save_path}")


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--unet", default=None)
    ap.add_argument("--patchcore_bank", default=None)
    ap.add_argument("--backbone", default="lightweight")
    ap.add_argument("--out", default="output/report.png",
                    help="리포트 저장 경로. 기본은 gitignore 대상인 output/ 아래")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    img = cv2.imread(args.image, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(args.image)

    p1 = run_p1(img)
    p2 = run_p2(img, args.unet, args.backbone, device=device)
    p3 = run_p3(img, args.patchcore_bank, device=device)

    verdict, n_fail, n_total, reasons, reasons_en = decide(p1, p2, p3)

    print("\n" + "=" * 55)
    print(f" VERDICT: {verdict}  (fail votes {n_fail}/{n_total})")
    print("=" * 55)
    for r in reasons:
        print("  " + r)

    make_report(img, p1, p2, p3, verdict, reasons_en, args.out)


if __name__ == "__main__":
    main()
