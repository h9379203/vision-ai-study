# Day 1. 개발 환경과 저장소 구조

- 목표:
  - uv로 Python 3.12 가상환경(`.venv`)을 만들고 numpy, OpenCV, PyTorch를 설치한다.
  - PyTorch가 Apple Silicon GPU(MPS)를 쓰는지 확인하고, CPU와 속도를 비교해 본다.
  - 70일 동안 쓸 저장소 구조(`labs/dayNN/`)와 재현 가능한 환경 기록 방식을 정한다.
- 예상 시간: 60분
- 준비물: `uv` (Homebrew 또는 공식 설치 스크립트), 인터넷 연결. 내려받는 용량은 Python 3.12 약 30MB, torch 약 80MB, torchvision 약 5MB, opencv-python 약 40MB, numpy 약 5MB로 합쳐서 200MB 안팎이다. 설치 후 `.venv` 크기는 0.5~1GB 정도다. 디스크 여유 18GB 기준으로 부담이 없다.

## 1. 개념

### 1.1 왜 가상환경이 필요한가

C/C++에서는 프로젝트마다 `-I`, `-L`, `rpath`, 툴체인 버전을 맞추고, 시스템 라이브러리와 충돌하지 않게 `/opt/xxx` 같은 prefix에 따로 설치하는 일이 흔하다. Python의 가상환경이 같은 역할이다.

- `.venv/` 디렉터리 하나가 독립된 prefix다. 안에 `bin/python`(인터프리터), `lib/python3.12/site-packages/`(설치된 패키지)가 들어 있다.
- `source .venv/bin/activate`는 `PATH` 앞에 `.venv/bin`을 붙이는 일이다. `LD_LIBRARY_PATH`를 바꾸는 것과 비슷한 수준의 환경 변수 조작이고, 이 환경이 마법을 부리는 것은 아니다.
- 패키지는 대부분 wheel(`.whl`)로 배포된다. 컴파일이 끝난 `.so`/`.dylib`가 들어 있는 zip 파일이다. `torch`나 `opencv-python`을 설치할 때 컴파일하지 않는 이유가 이것이다. 반대로 플랫폼(macOS arm64)과 Python 버전(cp312)이 맞아야 하므로, 버전을 3.12로 고정하는 의미가 있다.

### 1.2 uv

uv는 Rust로 만든 Python 패키지·환경 관리 도구다. pip, venv, pyenv가 하던 일을 하나로 처리하고 속도가 빠르다. 이 과정에서 쓰는 명령은 세 가지뿐이다.

- `uv venv --python 3.12`: 3.12 인터프리터를 (없으면 내려받아) `.venv`를 만든다.
- `uv pip install <패키지>`: 활성화된 환경 또는 `.venv`에 설치한다.
- `uv pip freeze`: 설치된 버전을 기록한다. `requirements.txt`가 `CMakeLists.txt`의 `find_package(... 4.9)` 버전 고정과 비슷한 역할을 한다.

### 1.3 패키지 네 가지

- **numpy**: 연속 메모리 위의 다차원 배열(`ndarray`). C의 `T*` + shape + stride 묶음이다. Day 3~4에서 자세히 본다.
- **OpenCV(`cv2`)**: 이미지 입출력, 변환, 카메라 캡처. PyPI 패키지명은 `opencv-python`이고 import 이름은 `cv2`다. 창을 띄우는 `imshow`가 필요하므로 GUI가 포함된 `opencv-python`을 쓴다(서버용 `-headless`가 아니다).
- **PyTorch(`torch`)**: 텐서 연산과 자동미분 프레임워크. 이 과정의 중심이다.
- **torchvision**: 이미지용 데이터셋, 변환, 사전학습 모델. Day 12 이후에 쓰지만 `torch`와 버전을 맞춰 같이 설치한다.

### 1.4 MPS

NVIDIA GPU가 없으므로 CUDA는 쓰지 않는다. 대신 PyTorch의 `mps` 백엔드가 Apple Silicon의 GPU를 Metal로 호출한다. 알아 둘 점은 세 가지다.

- 장치는 `torch.device("mps")`로 지정한다. 텐서를 `.to("mps")`로 옮기면 그 뒤 연산이 GPU에서 돈다.
- M4는 CPU와 GPU가 메모리를 공유(unified memory)하지만, PyTorch 입장에서는 장치가 나뉘어 있어서 텐서가 어느 장치에 있는지 맞춰야 한다. CPU 텐서와 MPS 텐서를 섞어 연산하면 오류가 난다.
- GPU 연산은 비동기다. 호출이 바로 반환되고 실제 계산은 뒤에서 진행된다. 비동기 I/O의 `send()`가 바로 리턴하는 것과 같다. 그래서 시간을 잴 때는 `torch.mps.synchronize()`로 끝날 때까지 기다린 뒤 재야 한다. 이걸 빼면 실제보다 훨씬 빠르게 나온다.
- 일부 연산은 MPS에 구현되어 있지 않을 수 있다. 그때는 환경 변수 `PYTORCH_ENABLE_MPS_FALLBACK=1`을 주면 해당 연산만 CPU로 돌려서 실행한다. 지금은 몰라도 되고, 나중에 오류 메시지에서 만나면 떠올리면 된다.

### 1.5 저장소 구조

```
~/vision-ai-study/
├── .venv/               # uv가 만든 가상환경 (git 제외)
├── .gitignore
├── requirements.txt     # uv pip freeze 결과
├── lessons/             # 교안 (dayNN.md)
├── labs/
│   ├── day01/           # 실습 코드는 날짜별 디렉터리
│   ├── day02/
│   └── ...
├── data/                # 데이터셋 (git 제외, 용량 기록)
└── models/              # 가중치 파일 (git 제외, 출처·라이선스 기록)
```

원칙은 세 가지다. 실습 코드는 날짜별로 분리한다. 큰 파일(데이터, 가중치)은 git에 넣지 않는다. 환경은 `requirements.txt`로 다시 만들 수 있어야 한다.

## 2. 실습

### 단계 1. uv 설치 확인

```bash
uv --version
```

없으면 둘 중 하나로 설치한다.

```bash
brew install uv
# 또는
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 단계 2. 저장소와 가상환경 만들기

```bash
cd ~/vision-ai-study
uv venv --python 3.12
source .venv/bin/activate
python --version
```

예상 출력(대략):

```
Using CPython 3.12.x
Creating virtual environment at: .venv
Python 3.12.x
```

활성화하면 프롬프트 앞에 `(vision-ai-study)` 같은 표시가 붙는다. 이후 모든 실습은 이 환경에서 한다.

### 단계 3. 패키지 설치

```bash
uv pip install numpy opencv-python torch torchvision
```

macOS arm64용 PyTorch wheel은 기본 PyPI에서 내려받는다. 별도 인덱스 URL은 필요 없다. 설치가 끝나면 버전을 기록한다.

```bash
uv pip freeze > requirements.txt
wc -l requirements.txt
```

다른 곳에서 같은 환경을 만들 때는 `uv venv --python 3.12` 후 `uv pip install -r requirements.txt`를 쓴다.

### 단계 4. 디렉터리 만들기

`.gitignore`는 저장소에 이미 있다(`.venv/`, `data/`, `models/`, 가중치 파일 등을 제외). 덮어쓰지 말고 필요한 줄만 추가한다.

```bash
mkdir -p labs/day01 data models
cat .gitignore
```

### 단계 5. 환경 점검 스크립트

`labs/day01/check_env.py`를 만든다.

```python
"""Day 1: 개발 환경 점검. numpy / OpenCV / PyTorch(MPS) 동작 확인."""
import platform
import sys
import time

import cv2
import numpy as np
import torch


def section(title: str) -> None:
    print(f"\n== {title} ==")


def check_python() -> None:
    section("Python")
    print("version :", sys.version.split()[0])
    print("machine :", platform.machine())      # arm64 여야 한다 (x86_64면 Rosetta)
    print("prefix  :", sys.prefix)              # .venv 경로여야 한다


def check_numpy() -> None:
    section("numpy")
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    print("version :", np.__version__)
    print("shape   :", a.shape, "dtype:", a.dtype)
    # strides는 바이트 단위다. C의 float a[3][4] 배치와 같다: (4*4, 4)
    print("strides :", a.strides)


def check_opencv() -> None:
    section("OpenCV")
    print("version :", cv2.__version__)
    img = np.zeros((120, 160, 3), dtype=np.uint8)   # H, W, C (BGR 순서)
    cv2.rectangle(img, (20, 20), (140, 100), (0, 255, 0), 2)
    ok, buf = cv2.imencode(".png", img)
    print("encode  :", ok, f"{len(buf)} bytes")


def bench_matmul(device: str, n: int = 2048, repeat: int = 10) -> float:
    x = torch.randn(n, n, device=device)
    y = torch.randn(n, n, device=device)
    for _ in range(3):                      # 워밍업
        _ = x @ y
    if device == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    for _ in range(repeat):
        _ = x @ y
    if device == "mps":
        torch.mps.synchronize()             # 비동기 실행이 끝날 때까지 대기
    return (time.perf_counter() - t0) / repeat * 1000   # ms


def check_torch() -> None:
    section("PyTorch")
    print("version :", torch.__version__)
    print("mps built     :", torch.backends.mps.is_built())
    print("mps available :", torch.backends.mps.is_available())
    if not torch.backends.mps.is_available():
        print("MPS를 쓸 수 없다. macOS 버전과 arm64 Python 여부를 확인할 것.")
        return
    dev = torch.device("mps")
    t = torch.ones(3, device=dev)
    print("tensor  :", t, "->", t.device)
    cpu_ms = bench_matmul("cpu")
    mps_ms = bench_matmul("mps")
    print(f"matmul 2048x2048 float32  cpu: {cpu_ms:.2f} ms   mps: {mps_ms:.2f} ms")


if __name__ == "__main__":
    check_python()
    check_numpy()
    check_opencv()
    check_torch()
```

실행한다.

```bash
python labs/day01/check_env.py
```

예상 출력(대략, 숫자는 환경마다 다르다):

```
== Python ==
version : 3.12.x
machine : arm64
prefix  : /Users/<you>/vision-ai-study/.venv

== numpy ==
version : 2.x.x
shape   : (3, 4) dtype: float32
strides : (16, 4)

== OpenCV ==
version : 4.x.x
encode  : True 1xx bytes

== PyTorch ==
version : 2.x.x
mps built     : True
mps available : True
tensor  : tensor([1., 1., 1.], device='mps:0') -> mps:0
matmul 2048x2048 float32  cpu: 8~20 ms   mps: 2~6 ms
```

확인할 지점은 `machine`이 `arm64`인지, `mps available`이 `True`인지, 그리고 `prefix`가 `.venv`를 가리키는지다. `machine`이 `x86_64`로 나오면 Rosetta 아래의 Python이 잡힌 것이므로 `.venv`를 지우고 다시 만든다.

### 단계 6. 직접 바꿔 보기

1. `bench_matmul`의 `n`을 256, 1024, 4096으로 바꿔 CPU와 MPS 시간을 표로 적어 본다. 작은 크기에서는 MPS가 이득이 없거나 오히려 느릴 수 있다. 그 이유를 커널 실행·전송 오버헤드 관점에서 한 줄로 써 본다.
2. `bench_matmul`에서 `torch.mps.synchronize()` 두 줄을 지우고 다시 돌려 본다. 시간이 얼마나 줄어 보이는지 확인하고, 그 값이 왜 의미가 없는지 설명해 본다.

## 3. 확인 문제

**문제 1.** 가상환경을 활성화한다는 것은 셸 환경에서 실제로 무엇을 바꾸는 일인가?

<details><summary>답</summary>
`PATH` 앞에 `.venv/bin`을 추가하고 프롬프트 표시를 바꾸는 것이 전부다. 그래서 `python`과 `pip` 명령이 `.venv/bin`의 것으로 해석된다. 활성화하지 않고 `.venv/bin/python`을 직접 실행해도 같은 환경이 쓰인다.
</details>

**문제 2.** `python -c "import torch"`가 `ModuleNotFoundError`를 내는데 `uv pip install torch`는 성공했다. 가능한 원인과 확인 방법은?

<details><summary>답</summary>
설치한 환경과 실행한 인터프리터가 다른 경우다. `which python`과 `python -c "import sys; print(sys.prefix)"`로 `.venv`의 Python인지 확인한다. 가상환경을 활성화하지 않았거나 시스템 Python이 먼저 잡힌 경우가 대표적이다. 링커 단계에서 다른 `.so`가 먼저 로드되는 문제와 같은 종류로 보면 된다.
</details>

**문제 3.** MPS에서 연산 시간을 잴 때 `torch.mps.synchronize()`를 호출해야 하는 이유는?

<details><summary>답</summary>
GPU 연산은 비동기로 제출되어 파이썬 호출이 계산 완료 전에 반환된다. 동기화 없이 재면 제출 시간만 재게 되어 실제 계산 시간보다 훨씬 짧게 나온다. 측정 시작 전에도 앞선 작업이 끝났는지 맞춰야 정확하다.
</details>

## 4. 더 보기

- uv 공식 문서: https://docs.astral.sh/uv/
- PyTorch MPS 백엔드 노트: https://docs.pytorch.org/docs/stable/notes/mps.html
- Apple, Metal에서 PyTorch 가속: https://developer.apple.com/metal/pytorch/

라이선스 참고: numpy(BSD 계열), OpenCV(Apache-2.0, 4.5.0 이후), PyTorch·torchvision(BSD 계열) 모두 상용 사용이 가능하다. 사전학습 가중치는 별도 라이선스이므로 Day 15에서 따로 다룬다.

## 5. 다음 시간

Day 2. C++ 개발자를 위한 Python 중급 문법: 타입 힌트, dataclass, 컨텍스트 매니저, 제너레이터, 예외를 C++과 비교해 익힌다.
