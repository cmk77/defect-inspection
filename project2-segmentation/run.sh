#!/usr/bin/env bash
# 프로젝트 2 — U-Net 세그멘테이션
# 사용법: bash run.sh   (venv 활성화 후)
set -e
cd "$(dirname "$0")"

echo "=== [1] pseudo-mask 데이터셋 생성 (프로젝트1 엔진 재사용) ==="
python3 make_pseudo_masks.py --save_enhanced

echo ""
echo "=== [2] U-Net 학습 (전처리 증강 ON, 경량 백본) ==="
python3 train_unet.py --backbone lightweight --use_preproc \
  --epochs 40 --batch 16 --out runs/with_preproc

echo ""
echo "=== [3] U-Net 학습 (전처리 OFF, A/B 대조군) ==="
python3 train_unet.py --backbone lightweight \
  --epochs 40 --batch 16 --out runs/no_preproc

echo ""
echo "=== A/B 결과 비교 ==="
echo "[with_preproc]"; cat runs/with_preproc/result.txt
echo "[no_preproc]";   cat runs/no_preproc/result.txt
