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

- 프로젝트 3은 첫 실행 시 **torchvision 사전학습 가중치 약 45MB**를 내려받습니다(ResNet 백본).
  이후에는 `~/.cache/torch` 에 캐시되어 재사용됩니다.
- 프로젝트 3의 산출물(`bank.pt`, `report.png`)은 `project3-anomaly/output/` 아래에 생성되며
  `.gitignore` 대상입니다. 저장소에 커밋된 데모용 `bank.pt`·`report.png`는 덮어쓰지 않습니다.

## 데이터셋

**NEU-DET (Northeastern University Surface Defect Database)**

- 출처: Kechen Song, Northeastern University — <http://faculty.neu.edu.cn/songkc/en/zdylm/263265/>
- 구성: 열연 강판 표면 결함 6클래스 × 300장 = **1,800장**, 그레이스케일 200×200
  (crazing / inclusion / patches / pitted_surface / rolled-in_scale / scratches)

### 라이선스 · 이용 조건

배포처는 별도의 라이선스 문구를 두지 않고, 사용 시 논문 인용을 요청합니다
("We would appreciate it if you cite our works when using the database").
본 저장소는 이를 **학술·연구 목적의 비상업적 사용**으로 한정해 다루며,
상업적 이용을 원하면 원 배포처의 허락을 받아야 합니다.

- K. Song and Y. Yan, "A noise robust method based on completed local binary patterns for
  hot-rolled steel strip surface defects," *Applied Surface Science*, vol. 285, pp. 858–864, Nov. 2013.
- Y. He, K. Song, Q. Meng, Y. Yan, "An End-to-end Steel Surface Defect Detection Approach via
  Fusing Multiple Hierarchical Features," *IEEE TIM*, 69(4), pp. 1493–1504, 2020.
- Y. Bao, K. Song, J. Liu, Y. Wang, Y. Yan, H. Yu, X. Li, "Triplet-Graph Reasoning Network for
  Few-shot Metal Generic Surface Defect Segmentation," *IEEE TIM*, 2021.

### 저장소 포함 범위

**Docker 데모 재현을 위해 train/validation 서브셋(1,800장)을 저장소에 포함합니다.**
`Dockerfile`이 `data/`를 이미지에 굽기 때문에, 데이터를 제거하면 데모 이미지 빌드가 깨집니다.
경로·구조는 [data/README.txt](data/README.txt)를 참고하세요.

## 결과 (참고치)

아래 수치는 이 저장소의 코드·데이터로 실제 실행해 얻은 값이며,
`project1-preprocess/results/per_class_summary.csv` 와
`project2-segmentation/runs/*/result.txt` 에 그대로 들어 있습니다.

### 프로젝트 1 — OpenCV 전처리 + 룰 기반 검출 (6클래스 × 240장)

| class | GT | Det | Matched | Recall | mIoU |
|---|---|---|---|---|---|
| crazing | 529 | 5,942 | 404 | 76.4% | 0.301 |
| inclusion | 737 | 6,042 | 687 | 93.2% | 0.431 |
| patches | 689 | 13,568 | 669 | 97.1% | 0.495 |
| pitted_surface | 384 | 3,677 | 311 | 81.0% | 0.651 |
| rolled-in_scale | 496 | 22,515 | 447 | 90.1% | 0.215 |
| scratches | 497 | 2,135 | 243 | 48.9% | 0.160 |

룰 기반이라 검출 수(Det)가 GT보다 훨씬 많습니다 — 재현율을 우선하고 과검을
후단(U-Net·PatchCore)에서 거르는 구성입니다. `scratches`는 가늘고 대비가 낮아
Recall·mIoU가 모두 가장 낮습니다.

### 프로젝트 2 — U-Net 세그멘테이션 A/B (lightweight 백본, 40 epoch)

| 조건 | best_val_iou |
|---|---|
| 전처리 증강 OFF (`runs/no_preproc`) | **0.5558** |
| 전처리 증강 ON (`runs/with_preproc`) | 0.5092 |

> 이 실행에서는 **전처리 증강을 켠 쪽이 오히려 낮았습니다**(−0.047).
> pseudo-mask 자체가 프로젝트 1의 룰 기반 출력이라, 전처리가 마스크 생성과
> 학습 입력 양쪽에 동시에 작용해 상관을 만든 것이 원인으로 보입니다.
> 단일 시드 1회 실행이라 분산을 통제하지 못했으므로 결론으로 보기 어렵고,
> 다중 시드 재실행이 남은 과제입니다.
