# Vision AI 학습 (10주, 70일)

교안 보기: https://h9379203.github.io/vision-ai-study/

정보보안 솔루션에 들어가는 Vision AI 엔진을 만들 때 필요한 기술을 하루 한 단원씩 익힌다.

- 대상: C/C++·Linux·네트워크 경력이 길고, Python은 스크립트 수준이며, 딥러닝은 처음인 개발자
- 하루 분량: 60~90분 (개념 → 실습 → 확인 문제)
- 환경: MacBook Pro M4, 메모리 24GB, PyTorch MPS 가속. 큰 모델 학습은 하지 않고 미세조정과 추론 위주로 한다.
- 디스크 여유가 작다. 데이터셋과 모델 파일은 작은 것만 받고 `data/`, `models/`에 두며 Git에 올리지 않는다.

## 다루는 기술

| 기술 | 주차 |
|---|---|
| Python 중급, numpy, OpenCV | 1 |
| PyTorch(텐서, autograd, 학습 루프, CNN) | 2 |
| 전이학습, 평가지표, 논문 읽기 | 3 |
| 객체 탐지(IoU, NMS, mAP, YOLO 계열) | 4~5 |
| 안면인식(검출 → 정렬 → 임베딩 → 매칭, ArcFace) | 6 |
| 위조얼굴탐지(PAD, APCER·BPCER·ACER) | 7 |
| Edge 추론(ONNX, ONNX Runtime C++, INT8 양자화) | 8~9 |
| SLM·VLM 로컬 실행과 보안 활용 | 10 |

전체 일정은 [CURRICULUM.md](CURRICULUM.md)에 있다.

## 진행 방식

- 매일 아침 그날의 교안이 `lessons/dayNN.html`로 추가되고, 요약이 Slack #study에 올라온다.
- 교안은 대화형 HTML이다. 그림을 누르거나 재생하며 개념을 보고, 실습 코드를 복사해 돌린다. GitHub 저장소 화면에서는 소스만 보이므로 위의 Pages 주소로 연다.
- 공통 스타일·스크립트는 `assets/`, 목록 페이지(`index.html`)는 `tools/build_index.py`가 만든다.
- 실습 코드는 `labs/dayNN/`에 직접 작성하고 커밋한다.
- 7일마다 주간 실습과 회고가 있다. 결과 수치(정확도, FPS, 지연시간)는 그 주 README에 남긴다.

## 라이선스 주의

상용 보안 제품에 들어갈 수 있는 기술이라 공부할 때부터 라이선스를 구분한다.

- Ultralytics YOLO: AGPL-3.0. 상용 제품에 넣으려면 별도 라이선스가 필요하다. 대안은 YOLOX(Apache-2.0) 등이다.
- InsightFace: 코드는 MIT, 사전학습 모델은 비상업 연구용.
- 위조얼굴탐지 공개 데이터셋(CelebA-Spoof, OULU-NPU 등): 대부분 학술용.
