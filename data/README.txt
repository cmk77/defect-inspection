이 폴더에 NEU-DET 데이터를 둡니다.

구조:
  data/NEU-DET/train/images/       (*.jpg)
  data/NEU-DET/train/annotations/  (*.xml)

이미 ~/defect-inspection/data/NEU-DET 에 배치되어 있다면 그대로 사용됩니다.
shared/paths.py 가 자동으로 이 경로를 탐색합니다.

(프로젝트 2 실행 시 data/seg_dataset/ 이 자동 생성됩니다)
(프로젝트 3에서 MVTec 쓰려면 data/mvtec/<category>/ 에 배치)
