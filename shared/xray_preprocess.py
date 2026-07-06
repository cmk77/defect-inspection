"""
xray_preprocess.py
====================
산업 표면/투과 결함 검사용 고전 영상처리 전처리 엔진 (7단계).

NEU-DET 강판 표면 결함(광학) 데이터로 개발했으나, 7단계 기법 자체는
X-ray 등 저대비 흑백 검사영상에 공통으로 전이되도록 설계됨.
프로젝트 1(룰 기반 검사), 2(U-Net 증강), 3(이상탐지 정규화)에서 공통 호출.

7-stage pipeline:
  1) Grayscale   - 단일 채널 농도 영상 확보
  2) Denoise     - Gaussian vs Median (점잡음엔 Median)
  3) CLAHE       - 적응형 히스토그램 평활화로 저대비 결함 대비 강화 (핵심)
  4) Threshold   - Otsu / Adaptive 이진화로 결함 후보 분리
  5) Morphology  - opening/closing 으로 잡음 제거 + 결함 연결
  6) Canny       - 결함 경계 추출
  7) Contour     - 윤곽 검출 + 바운딩박스 + 면적/둘레 정량화

Author: (작성자)
"""

import cv2
import numpy as np


# ---------------------------------------------------------------------------
# 개별 단계 함수 (각 단계를 독립 호출 가능하게 분리 — 실험/디버깅 용이)
# ---------------------------------------------------------------------------

def step1_grayscale(img):
    """1단계: 그레이스케일 확보. 이미 흑백이면 그대로, 컬러면 변환."""
    if img.ndim == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img.copy()


def step2_denoise(gray, method="median", ksize=3):
    """2단계: 노이즈 제거.
    method='median' (점잡음/디텍터 잡음에 강함) 또는 'gaussian'.
    X-ray 양자(Poisson) 노이즈에는 median이 일반적으로 유리.
    """
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    elif method == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    raise ValueError("method must be 'median' or 'gaussian'")


def step2b_background_suppress(denoised, method="blackhat", ksize=21):
    """2.5단계(선택): 배경 불균일 억제.

    X-ray 두께차/광학 조명기울기로 배경 밝기가 위치마다 다를 때, 전역
    이진화가 한쪽을 통째로 결함으로 오검출하는 문제를 해결.

    method:
      'blackhat'  - 모폴로지 black-hat. 매끈한 배경 위의 '어두운 작은 결함'
                    (개재물/기공/이물질)을 밝게 추출. invert 불필요해짐.
      'flatfield' - 큰 커널 블러로 배경 추정 후 나눗셈 정규화.
      'none'      - 통과(텍스처성 결함 등 배경 억제가 불필요한 경우).

    주의: 'blackhat' 사용 시 결함이 '밝게' 바뀌므로 step4_threshold의
    invert=False 로 두어야 함.
    """
    if method == "none":
        return denoised, False  # (image, defect_is_bright?)
    if method == "blackhat":
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        out = cv2.morphologyEx(denoised, cv2.MORPH_BLACKHAT, k)
        return out, True
    if method == "flatfield":
        bg = cv2.GaussianBlur(denoised, (ksize | 1, ksize | 1), 0)
        corr = denoised.astype(np.float32) / (bg.astype(np.float32) + 1e-6)
        out = np.clip(corr * 128, 0, 255).astype(np.uint8)
        return out, False
    raise ValueError("method must be 'blackhat', 'flatfield', or 'none'")


def step3_clahe(denoised, clip_limit=3.0, tile_grid=(8, 8)):
    """3단계: CLAHE 적응형 히스토그램 평활화.
    저대비 영상에서 결함 대비를 국소적으로 끌어올림. 파이프라인의 핵심.
    """
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
    return clahe.apply(denoised)


def step4_threshold(enhanced, method="otsu", invert=True,
                    block_size=35, C=5):
    """4단계: 이진화로 결함 후보 영역 분리.
    method='otsu' (전역) 또는 'adaptive' (국소, 배경 불균일에 강함).
    invert=True : 결함이 배경보다 어두운 경우(개재물/기공) 흰색으로 뒤집음.
    """
    ttype = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    if method == "otsu":
        _, binary = cv2.threshold(enhanced, 0, 255, ttype + cv2.THRESH_OTSU)
    elif method == "adaptive":
        atype = (cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY)
        binary = cv2.adaptiveThreshold(
            enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            atype, block_size, C)
    else:
        raise ValueError("method must be 'otsu' or 'adaptive'")
    return binary


def step5_morphology(binary, ksize=3, open_iter=1, close_iter=2):
    """5단계: 모폴로지 연산.
    opening(침식→팽창) = 미세 잡음 제거
    closing(팽창→침식) = 끊긴 결함 영역 연결
    """
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel,
                              iterations=open_iter)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel,
                              iterations=close_iter)
    return closed


def step6_canny(morph, low=50, high=150):
    """6단계: Canny 엣지 검출로 결함 경계 추출."""
    return cv2.Canny(morph, low, high)


def step7_contours(morph, min_area=15):
    """7단계: 윤곽 검출 + 바운딩박스 + 정량화.
    morph(이진 마스크)에서 contour를 찾아 결함 후보 박스/면적/둘레 산출.
    반환: list of dict [{bbox:(x,y,w,h), area, perimeter}, ...]
    """
    contours, _ = cv2.findContours(
        morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    results = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:          # 너무 작은 잡음 윤곽 제거
            continue
        x, y, w, h = cv2.boundingRect(c)
        perim = cv2.arcLength(c, True)
        results.append({
            "bbox": (x, y, w, h),
            "area": float(area),
            "perimeter": float(perim),
        })
    return results


# ---------------------------------------------------------------------------
# 전체 파이프라인 (단계별 중간결과를 모두 반환 — 시각화/실험용)
# ---------------------------------------------------------------------------

def run_pipeline(img,
                 denoise_method="median",
                 bg_method="blackhat",
                 bg_ksize=21,
                 thresh_method="otsu",
                 invert=True,
                 clahe_clip=2.0,
                 min_area=20,
                 morph_ksize=3,
                 open_iter=1,
                 close_iter=1):
    """7단계 전체를 순차 실행하고 모든 중간 산출물을 dict로 반환.

    bg_method='blackhat' 사용 시 결함이 밝아지므로 내부에서 invert를
    자동으로 뒤집어 일관성 유지.

    Returns
    -------
    stages : dict  - 각 단계 결과 이미지
    detections : list - 7단계 contour 검출 결과
    """
    g = step1_grayscale(img)
    d = step2_denoise(g, method=denoise_method)
    bg, defect_bright = step2b_background_suppress(
        d, method=bg_method, ksize=bg_ksize)
    c = step3_clahe(bg, clip_limit=clahe_clip)

    # black-hat 등으로 결함이 밝아졌으면 invert 반전
    eff_invert = (not defect_bright) if defect_bright else invert
    b = step4_threshold(c, method=thresh_method, invert=eff_invert)

    m = step5_morphology(b, ksize=morph_ksize,
                         open_iter=open_iter, close_iter=close_iter)
    e = step6_canny(m)
    detections = step7_contours(m, min_area=min_area)

    stages = {
        "1_grayscale": g,
        "2_denoise": d,
        "2b_bg_suppress": bg,
        "3_clahe": c,
        "4_threshold": b,
        "5_morphology": m,
        "6_canny": e,
    }
    return stages, detections


# ---------------------------------------------------------------------------
# IoU 평가 유틸 (7단계 검출 vs XML 정답 비교)
# ---------------------------------------------------------------------------

def iou(boxA, boxB):
    """두 박스의 IoU. 박스 포맷: (x, y, w, h)."""
    ax1, ay1, aw, ah = boxA
    ax2, ay2 = ax1 + aw, ay1 + ah
    bx1, by1, bw, bh = boxB
    bx2, by2 = bx1 + bw, by1 + bh

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def match_detections(detections, gt_boxes, iou_thresh=0.1):
    """검출 박스를 정답 박스에 그리디 매칭.
    반환: matches[(det_idx, gt_idx, iou)], 그리고 정답별 best IoU 리스트.
    """
    matches = []
    used_gt = set()
    det_boxes = [d["bbox"] for d in detections]

    # 모든 (det, gt) IoU 계산 후 큰 순으로 매칭
    pairs = []
    for di, db in enumerate(det_boxes):
        for gi, gb in enumerate(gt_boxes):
            pairs.append((iou(db, gb), di, gi))
    pairs.sort(reverse=True)

    used_det = set()
    for v, di, gi in pairs:
        if v < iou_thresh:
            break
        if di in used_det or gi in used_gt:
            continue
        matches.append((di, gi, v))
        used_det.add(di)
        used_gt.add(gi)

    # 정답별 best IoU (매칭 안 된 정답은 0)
    gt_best = []
    for gi, gb in enumerate(gt_boxes):
        best = max([iou(db, gb) for db in det_boxes], default=0.0)
        gt_best.append(best)

    return matches, gt_best
