#!/usr/bin/env bash
# 프로젝트 3 — PatchCore 이상탐지 + 통합 검사
# 사용법: bash run.sh   (venv 활성화 후)
#
# 데이터 구조 독립적: images가 클래스 폴더든 평면이든
# find 로 inclusion_1.jpg 의 실제 위치를 찾아 사용.
set -e
cd "$(dirname "$0")"

IMG_DIR="../data/NEU-DET/train/images"

# 산출물은 모두 output/ 아래에 쓴다(.gitignore 대상) — 저장소에 커밋된
# 데모용 bank.pt·report.png 를 덮어쓰지 않기 위함.
OUT_DIR="output"
mkdir -p "$OUT_DIR"

echo "=== [1] PatchCore 메모리뱅크 구축 (NEU 소스) ==="
echo "    * MVTec 쓰려면: python3 build_bank.py --source mvtec --category bottle"
# 새 인자: coreset_size(메모리뱅크 패치수), max_patches(상한), max_images(이미지수 제한)
python3 build_bank.py --source neu --coreset_size 2000 --max_patches 120000 --max_images 200 \
  --out "$OUT_DIR/bank.pt"

echo ""
echo "=== [2] 통합 검사 파이프라인 (P1+P3, U-Net 있으면 P2도) ==="
# 클래스 폴더/평면 구조 양쪽 대응: find 로 inclusion_1.jpg 실제 위치 검색
TEST_IMG=$(find "$IMG_DIR" -name "inclusion_1.jpg" 2>/dev/null | head -1)
if [ -z "$TEST_IMG" ]; then
  TEST_IMG=$(find "$IMG_DIR" -name "*.jpg" 2>/dev/null | head -1)
fi
echo "    테스트 이미지: $TEST_IMG"

UNET="../project2-segmentation/runs/with_preproc/best.pt"
if [ -f "$UNET" ]; then
  python3 integrated_pipeline.py \
    --image "$TEST_IMG" \
    --unet "$UNET" --patchcore_bank "$OUT_DIR/bank.pt" --out "$OUT_DIR/report.png"
else
  echo "(U-Net 가중치 없음 → P1+P3 만으로 실행. 프로젝트2 먼저 돌리면 P2도 연결됨)"
  python3 integrated_pipeline.py \
    --image "$TEST_IMG" \
    --patchcore_bank "$OUT_DIR/bank.pt" --out "$OUT_DIR/report.png"
fi

echo ""
echo "완료. 생성물: $OUT_DIR/bank.pt, $OUT_DIR/report.png"
