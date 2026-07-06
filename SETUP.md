# 산업 결함 검사 시스템 — 프로젝트 1·2·3

WSL2 Ubuntu + RTX 6000 Ada 환경용. NEU-DET 강판 결함 데이터 기반
end-to-end 검사 PoC (전처리 → 세그멘테이션 → 이상탐지).

---

## 폴더 구조

```
/home/mozi/defect-inspection/
├── shared/                      # 공통 모듈 (3개 프로젝트가 공유)
│   ├── paths.py                 #   데이터 경로 자동 탐색 (한 곳에서 관리)
│   └── xray_preprocess.py       #   7단계 전처리 엔진
├── data/
│   └── NEU-DET/                 # 데이터 (이미 배치됨)
│       └── train/{images,annotations}/
├── project1-preprocess/         # 프로젝트 1
│   ├── project1_demo.py
│   ├── batch_process.py
│   └── run.sh
├── project2-segmentation/       # 프로젝트 2
│   ├── make_pseudo_masks.py
│   ├── unet_model.py
│   ├── train_unet.py
│   └── run.sh
├── project3-anomaly/            # 프로젝트 3
│   ├── patchcore.py
│   ├── build_bank.py
│   ├── integrated_pipeline.py
│   └── run.sh
├── requirements.txt
├── venv/                        # 가상환경 (아래에서 생성)
└── SETUP.md                     # 이 파일
```

> **경로는 자동 처리됨.** `shared/paths.py`가 `data/NEU-DET`를 자동 탐색하므로,
> 각 스크립트를 인자 없이 실행해도 데이터를 찾습니다. NEU 내부 구조가
> `train/images`든 클래스 폴더가 바로 있든 자동 대응합니다.

---

## 1. 환경 세팅 (최초 1회)

### venv 선택 이유
논문(`k-ahfm`)이 venv 기반이고 WSL2 리눅스 환경이므로 **venv로 통일**.
conda 불필요 (GPU 런타임은 pip torch에 포함).

### 세팅 명령

```bash
# WSL Ubuntu 진입 후
cd ~/defect-inspection

# venv 생성 + 활성화
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip

# PyTorch 먼저 (CUDA 12.4 빌드 — 드라이버 595.71/CUDA13.2와 호환)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# GPU 인식 확인 (필수)
python -c "import torch; print('CUDA:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0))"
#   → CUDA: True / GPU: NVIDIA RTX 6000 Ada Generation  (확인됨)

# 나머지 패키지
pip install -r requirements.txt
```

### 이후 매 작업 시
```bash
cd ~/defect-inspection
source venv/bin/activate    # 이것만 먼저
```

---

## 2. 프로젝트 실행

각 프로젝트 폴더의 `run.sh`로 전체 과정을 한 번에 실행하거나,
개별 명령을 직접 실행할 수 있습니다.

### 프로젝트 1 — OpenCV 전처리
```bash
cd ~/defect-inspection/project1-preprocess
bash run.sh
```
또는 개별:
```bash
python3 project1_demo.py --bg blackhat            # inclusion 자동 데모
python3 batch_process.py                          # 6클래스 IoU 통계
```
생성물: `out_*.png`, `results/per_class_summary.csv`

### 프로젝트 2 — U-Net 세그멘테이션
```bash
cd ~/defect-inspection/project2-segmentation
bash run.sh
```
또는 개별:
```bash
python3 make_pseudo_masks.py --save_enhanced      # 프로젝트1 엔진으로 마스크 생성
python3 train_unet.py --backbone lightweight --use_preproc --epochs 40 --batch 16 --out runs/with_preproc
python3 train_unet.py --backbone lightweight --epochs 40 --batch 16 --out runs/no_preproc
```
> RTX 6000 Ada(48GB)면 `--batch 32` 이상도 가능. A/B 결과는 각 `runs/*/result.txt`.

### 프로젝트 3 — 이상탐지 + 통합
```bash
cd ~/defect-inspection/project3-anomaly
bash run.sh
```
또는 개별:
```bash
python3 build_bank.py --source neu                # 메모리뱅크 (NEU)
# MVTec 쓰려면 data/mvtec/<cat>/train/good 배치 후:
# python3 build_bank.py --source mvtec --category bottle
python3 integrated_pipeline.py --image ../data/NEU-DET/train/images/inclusion_1.jpg --patchcore_bank bank.pt --out report.png
```
생성물: `bank.pt`, `report.png`

---

## 3. 실행 순서 (전체)

프로젝트는 1 → 2 → 3 순서로 의존합니다 (P3 통합이 P2 가중치를 사용).

```bash
source ~/defect-inspection/venv/bin/activate

cd ~/defect-inspection/project1-preprocess && bash run.sh
cd ~/defect-inspection/project2-segmentation && bash run.sh
cd ~/defect-inspection/project3-anomaly && bash run.sh
```

---

## 트러블슈팅

| 증상 | 해결 |
|---|---|
| `CUDA: False` | torch를 cu124로 재설치. WSL GPU 패스스루는 논문이 돌았으면 정상 |
| `NEU 이미지를 찾을 수 없습니다` | `python3 shared/paths.py` 로 인식 경로 확인. data/NEU-DET 위치 점검 |
| `ModuleNotFoundError: paths` | 스크립트를 해당 프로젝트 폴더 안에서 실행했는지 확인 (run.sh 사용 권장) |
| import 에러 (xray_preprocess) | shared/ 가 같은 레벨에 있는지 확인 |
| 배치 클래스 못 찾음 | NEU 폴더명이 crazing/inclusion/patches/pitted_surface/rolled-in_scale/scratches 인지 확인 |

## 경로 디버깅
```bash
cd ~/defect-inspection/shared && python3 paths.py
# 인식된 ROOT/DATA/NEU 경로와 발견된 jpg/xml 개수 출력
```
