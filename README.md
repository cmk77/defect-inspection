# 산업 결함 검사 (Defect Inspection)

NEU-DET 강판 표면 결함 데이터셋 기반 검사 파이프라인 PoC.
**OpenCV 전처리 → U-Net 세그멘테이션 → PatchCore 이상탐지** 3단계로 구성됩니다.

## Docker로 바로 실행 (권장)

데이터셋과 학습된 가중치가 이미지에 포함되어 있어, GPU 없이 CPU만으로 바로 실행됩니다.

```bash
docker pull ghcr.io/cmk77/defect-inspection:latest
docker run --rm -v "$PWD/output:/app/output" ghcr.io/cmk77/defect-inspection:latest
```

실행이 끝나면 `output/` 폴더에 결과물이 생성됩니다.

| 결과물 | 내용 |
|---|---|
| `out_*.png` | 전처리 단계별 시각화 및 결함 검출 결과 (프로젝트 1) |
| `per_class_summary.csv` | 6개 결함 클래스 IoU 통계 (프로젝트 1) |
| `report.png` | U-Net + PatchCore 통합 검사 리포트 (프로젝트 2·3) |

## 로컬 실행

```bash
git clone https://github.com/cmk77/defect-inspection.git
cd defect-inspection

python3 -m venv venv && source venv/bin/activate
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu   # GPU면 cu124
pip install -r requirements.txt

bash project1-preprocess/run.sh     # 전처리 + 검출 통계
bash project2-segmentation/run.sh   # U-Net 학습 A/B (GPU 권장)
bash project3-anomaly/run.sh        # PatchCore + 통합 검사
```
