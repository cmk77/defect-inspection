#!/usr/bin/env bash
# 프로젝트 1 — OpenCV 전처리 파이프라인
# 사용법: bash run.sh   (venv 활성화 후)
#
# 데이터 구조 독립적: images가 클래스 폴더(images/crazing/...)든
# 평면(images/crazing_1.jpg)이든 find 로 실제 경로를 찾아 처리.
set -e
cd "$(dirname "$0")"

IMG_DIR="../data/NEU-DET/train/images"
ANN_DIR="../data/NEU-DET/train/annotations"

# 산출물은 모두 output/ 아래에 쓴다(.gitignore 대상) — 저장소에 커밋된
# out_*.png·results/*.csv 는 README 참고치의 근거이므로 덮어쓰지 않는다.
OUT_DIR="output"
mkdir -p "$OUT_DIR"

echo "=== [1] inclusion 단일 데모 (자동 경로) ==="
python3 project1_demo.py --bg blackhat --out_prefix "$OUT_DIR/out_inclusion"

echo ""
echo "=== [2] crazing 대조군 데모 ==="
# crazing 은 배경억제 끄고 invert
# 클래스 폴더/평면 구조 양쪽 대응: find 로 실제 위치를 검색
CRAZING_IMG=$(find "$IMG_DIR" -name "crazing_1.jpg" 2>/dev/null | head -1)
CRAZING_XML=$(find "$ANN_DIR" -name "crazing_1.xml" 2>/dev/null | head -1)
if [ -n "$CRAZING_IMG" ] && [ -n "$CRAZING_XML" ]; then
  python3 project1_demo.py \
    --image "$CRAZING_IMG" \
    --xml   "$CRAZING_XML" \
    --bg none --invert --out_prefix "$OUT_DIR/out_crazing"
else
  echo "(crazing_1 파일을 찾지 못해 스킵)"
fi

echo ""
echo "=== [3] 6클래스 전체 배치 (IoU 통계 CSV) ==="
python3 batch_process.py --out "$OUT_DIR/results"

echo ""
echo "완료. 생성물: $OUT_DIR/out_*.png, $OUT_DIR/results/per_class_summary.csv"
