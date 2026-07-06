"""
paths.py  (shared)
==================
프로젝트 1·2·3 공통 경로 설정. 데이터 위치를 여기 한 곳에서 관리.

폴더 구조 (WSL2 Ubuntu):
  /home/mozi/defect-inspection/
  ├── shared/        ← 이 파일 + xray_preprocess.py
  ├── data/NEU-DET/  ← 데이터
  ├── project1-preprocess/
  ├── project2-segmentation/
  └── project3-anomaly/

각 프로젝트 스크립트는 맨 위에서:
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
    from paths import DATA_ROOT, NEU_ROOT, find_neu_images, find_neu_annotations
하면 경로를 신경 쓸 필요 없음.
"""

import os
import glob

# ── 루트 경로 ──────────────────────────────────────────────
# 이 파일(shared/paths.py) 기준으로 defect-inspection 루트를 계산
SHARED_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SHARED_DIR, ".."))   # defect-inspection/

DATA_ROOT = os.path.join(ROOT, "data")                   # .../data
NEU_ROOT = os.path.join(DATA_ROOT, "NEU-DET")            # .../data/NEU-DET

# 세그멘테이션 데이터셋(프로젝트 2가 생성)
SEG_DATASET = os.path.join(DATA_ROOT, "seg_dataset")

# MVTec (프로젝트 3, 선택)
MVTEC_ROOT = os.path.join(DATA_ROOT, "mvtec")


# ── NEU-DET 내부 구조 자동 탐색 ────────────────────────────
# 배포본마다 train/images 가 있거나, 클래스 폴더가 바로 있거나 제각각.
# 아래 함수가 어떤 구조든 images / annotations 폴더를 찾아줌.

def _first_existing(*candidates):
    for c in candidates:
        if c and os.path.isdir(c):
            return c
    return None


def find_neu_images(split="train"):
    """NEU 이미지 루트를 자동 탐색. 못 찾으면 None.

    탐색 우선순위:
      NEU-DET/<split>/images
      NEU-DET/<split>            (이미지/클래스폴더가 바로 있는 경우)
      NEU-DET/images
      NEU-DET/IMAGES
      NEU-DET                    (최후)
    """
    cand = _first_existing(
        os.path.join(NEU_ROOT, split, "images"),
        os.path.join(NEU_ROOT, split, "IMAGES"),
        os.path.join(NEU_ROOT, split),
        os.path.join(NEU_ROOT, "images"),
        os.path.join(NEU_ROOT, "IMAGES"),
        NEU_ROOT,
    )
    return cand


def find_neu_annotations(split="train"):
    """NEU XML(annotation) 루트를 자동 탐색. 못 찾으면 None."""
    cand = _first_existing(
        os.path.join(NEU_ROOT, split, "annotations"),
        os.path.join(NEU_ROOT, split, "ANNOTATIONS"),
        os.path.join(NEU_ROOT, split, "label"),
        os.path.join(NEU_ROOT, split, "labels"),
        os.path.join(NEU_ROOT, "annotations"),
        os.path.join(NEU_ROOT, "ANNOTATIONS"),
        NEU_ROOT,
    )
    return cand


def describe():
    """현재 인식된 경로를 출력 (디버깅용)."""
    print(f"ROOT        : {ROOT}")
    print(f"DATA_ROOT   : {DATA_ROOT}")
    print(f"NEU_ROOT    : {NEU_ROOT}  (exists={os.path.isdir(NEU_ROOT)})")
    img = find_neu_images("train")
    ann = find_neu_annotations("train")
    print(f"NEU images  : {img}")
    if img:
        n_jpg = len(glob.glob(os.path.join(img, "**", "*.jpg"), recursive=True))
        n_png = len(glob.glob(os.path.join(img, "**", "*.png"), recursive=True))
        print(f"              ({n_jpg} jpg, {n_png} png found recursively)")
    print(f"NEU annots  : {ann}")
    if ann:
        n_xml = len(glob.glob(os.path.join(ann, "**", "*.xml"), recursive=True))
        print(f"              ({n_xml} xml found recursively)")


if __name__ == "__main__":
    describe()
