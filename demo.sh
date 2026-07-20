#!/usr/bin/env bash
# 전체 파이프라인 데모 (Docker 컨테이너 기본 실행 스크립트)
# 학습된 가중치(best.pt, bank.pt)가 내장되어 있어 학습 없이 바로 결과를 확인합니다.
set -e

OUT=/app/output
mkdir -p "$OUT"

echo "============================================================"
echo " 산업 결함 검사 파이프라인 데모 (NEU-DET, CPU)"
echo " 전처리(OpenCV) → U-Net 세그멘테이션 → PatchCore 이상탐지"
echo "============================================================"

echo ""
echo "=== [1/3] 프로젝트 1 — OpenCV 전처리 & 결함 검출 ==="
cd /app/project1-preprocess
python3 project1_demo.py --bg blackhat --out_prefix out_inclusion

CRAZING_IMG=$(find /app/data/NEU-DET -name "crazing_1.jpg" | head -1)
CRAZING_XML=$(find /app/data/NEU-DET -name "crazing_1.xml" | head -1)
if [ -n "$CRAZING_IMG" ] && [ -n "$CRAZING_XML" ]; then
  python3 project1_demo.py --image "$CRAZING_IMG" --xml "$CRAZING_XML" \
    --bg none --invert --out_prefix out_crazing
fi

echo ""
echo "--- 6개 결함 클래스 배치 통계 (클래스당 30장) ---"
python3 batch_process.py --out results --limit 30
cp -f out_*.png "$OUT"/ 2>/dev/null || true
cp -f results/per_class_summary.csv results/per_image.csv "$OUT"/ 2>/dev/null || true

echo ""
echo "=== [2/3] 프로젝트 2 — U-Net 세그멘테이션 A/B 결과 (사전 학습 완료) ==="
echo "[전처리 증강 ON ]"; cat /app/project2-segmentation/runs/with_preproc/result.txt
echo "[전처리 증강 OFF]"; cat /app/project2-segmentation/runs/no_preproc/result.txt
echo "(컨테이너 안에서 재학습하려면: cd /app/project2-segmentation && bash run.sh)"

echo ""
echo "=== [3/3] 프로젝트 3 — PatchCore 이상탐지 + 통합 검사 리포트 ==="
cd /app/project3-anomaly
TEST_IMG=$(find /app/data/NEU-DET -name "inclusion_1.jpg" | head -1)
echo "테스트 이미지: $TEST_IMG"
python3 integrated_pipeline.py \
  --image "$TEST_IMG" \
  --unet ../project2-segmentation/runs/with_preproc/best.pt \
  --patchcore_bank bank.pt \
  --out "$OUT/report.png"

echo ""
echo "============================================================"
echo " 데모 완료 — 결과물 (/app/output):"
ls -lh "$OUT"
echo ""
echo " 호스트에 마운트했다면 ./output 폴더에서 확인하세요."
echo "============================================================"
