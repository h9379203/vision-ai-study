# Day 5. OpenCV 1: 이미지 입출력과 기본 처리

- 목표:
  - `cv2.imread`/`imwrite`로 이미지를 읽고 쓰며, PNG(무손실)와 JPEG(손실)의 차이와 읽기 실패 처리를 익힌다.
  - OpenCV의 BGR 순서와 `(x, y)`·`(w, h)` 인자 순서를 numpy의 RGB·`[y, x]`와 구분하고, 리사이즈·색공간 변환(GRAY, HSV)을 쓴다.
  - 사각형·원·선·텍스트를 그려 탐지 결과 표시(박스 + 라벨)를 직접 만든다.
- 예상 시간: 70분
- 준비물: 없음. Day 1의 `.venv`에 설치한 opencv-python과 numpy를 쓴다. 내려받는 파일은 없고 Day 4처럼 합성 이미지를 만든다. 결과 파일은 합쳐서 1MB 미만이다. OpenCV는 Apache-2.0(4.5 이후)이라 상용 가능하다.

## 1. 개념

### 1.1 OpenCV 이미지는 numpy 배열이다

Python의 OpenCV(`cv2`)는 이미지를 Day 4에서 본 `(H, W, C)` `uint8` ndarray로 주고받는다. C++의 `cv::Mat`이 파이썬에서는 ndarray로 보인다. 그래서 슬라이싱, 마스크, `astype`을 그대로 쓸 수 있다. 다만 다음 규칙이 다르다.

| 항목 | numpy | OpenCV |
|---|---|---|
| 채널 순서 | 규칙 없음 | `imread`는 **BGR** |
| 위치 지정 | `img[y, x]` | 점은 `(x, y)` |
| 크기 지정 | `shape = (H, W)` | `resize` 인자는 `(w, h)` |

BGR은 초기 카메라·Windows 비트맵 관례에서 왔다. 변환 없이 RGB 모델(대부분의 PyTorch 모델, PIL, matplotlib)에 넣으면 오류 없이 정확도만 떨어진다. 규칙은 하나다. **OpenCV 함수에 넘기는 색 튜플과 배열은 BGR이다.** 모델 입력으로 바꾸는 시점에만 RGB로 바꾼다.

### 1.2 입출력

- `cv2.imread(path)`는 기본값이 `IMREAD_COLOR`라 3채널 BGR `uint8`로 읽는다. `IMREAD_GRAYSCALE`은 `(H, W)`, `IMREAD_UNCHANGED`는 알파 채널까지(`(H, W, 4)` BGRA) 준다. 휴대폰 사진의 EXIF 회전은 기본으로 적용된다.
- **실패해도 예외가 없다.** 경로가 틀리거나 파일이 깨지면 `None`을 돌려준다(경고만 stderr에 나온다). C의 `fopen` 반환값을 검사하듯 `is None`을 항상 확인한다. 이후 `None.shape`에서 엉뚱한 곳에서 터진다.
- `cv2.imwrite(path, img)`는 확장자로 형식을 정하고 성공 여부를 `bool`로 준다. 배열을 BGR로 해석해 저장한다. RGB 배열을 그대로 저장하면 빨강과 파랑이 뒤바뀐다.
- PNG는 무손실이고, JPEG는 손실이다(품질 0~100, 기본 95). JPEG 재압축은 픽셀 값을 바꾼다. 모델 학습·평가용 이미지를 반복 저장할 때는 PNG를 쓰는 편이 안전하다.

### 1.3 리사이즈와 보간

- `cv2.resize(img, (w, h))`. `shape`는 `(h, w, c)`로 나오므로 순서가 뒤집힌다. `cv2.resize(img, None, fx=0.5, fy=0.5)`로 배율을 줄 수도 있다.
- 보간(interpolation)은 새 픽셀 값을 원본에서 어떻게 정하느냐다. `INTER_NEAREST`는 가장 가까운 한 픽셀을 복사(빠르지만 계단), `INTER_LINEAR`는 주변 4픽셀 가중 평균(기본값), `INTER_CUBIC`은 16픽셀. **축소에는 `INTER_AREA`**를 쓴다. 원본 픽셀을 빠짐없이 평균하므로 얇은 선이나 작은 물체가 빠지지 않는다. 신호처리의 앨리어싱(샘플링 간격보다 촘촘한 패턴이 왜곡되는 현상)과 같은 문제다. 1080p 프레임을 모델 입력 크기로 줄이는 일이 앞으로 매일 나온다.

### 1.4 색공간

- GRAY: 가중합 `0.299R + 0.587G + 0.114B`(Day 4). `cvtColor`는 같은 식을 정수 고정소수점으로 계산한다. 결과는 `(H, W)`다.
- HSV: 색상(H), 채도(S), 명도(V)로 나눈다. OpenCV `uint8`에서 **H는 0~179**(각도/2), S·V는 0~255다. "빨강만 골라내기" 같은 색 조건은 RGB보다 HSV가 쉽다. 빨강은 색상환의 0° 근처라 H가 0 쪽과 179 쪽 양끝에 걸린다. 마스크 두 개를 합쳐야 한다.
- `cv2.inRange(img, lo, hi)`는 범위 안이면 255, 밖이면 0인 `uint8` 마스크를 만든다. Day 4의 불리언 마스크와 같은 용도다.

### 1.5 그리기

`rectangle`, `circle`, `line`, `putText`는 **이미지를 제자리에서 수정**한다(원본 보존이 필요하면 `.copy()`). 그리기 대상은 쓰기 가능한 연속 배열이어야 한다. Day 4의 `img[..., ::-1]`처럼 음수 stride인 view에 그리면 오류가 나므로 `cvtColor`나 `ascontiguousarray`로 만든 배열에 그린다.

- `rectangle(img, (x1, y1), (x2, y2), color, thickness)`는 **양 끝점을 모두 포함**한다. 슬라이싱의 끝이 미포함인 것과 다르다. `thickness=-1`(`cv2.FILLED`)은 채운다.
- `putText`의 위치는 글자의 **왼쪽 아래**이고, 기본 Hershey 폰트는 영문·숫자만 그린다(한글은 `?`로 나온다). 라벨 배경 크기는 `cv2.getTextSize`로 구한다. 한글이 필요하면 이후에 PIL로 그린다.
- `cv2.LINE_AA`는 안티앨리어싱이다. 선이 매끈해지는 대신 약간 느리다.

### 1.6 `cv2.add`는 포화 연산이다

Day 4에서 `uint8` 덧셈은 감긴다고 했다(255 + 50 = 49). `cv2.add`, `cv2.subtract`는 처음부터 0~255로 포화시킨다. 주의할 점은 `cv2.add(img, 50)`처럼 파이썬 스칼라를 주면 첫 번째 채널에만 더해진다는 것이다. 같은 크기의 배열을 만들어 넘기는 편이 안전하다.

## 2. 실습

### 단계 1. 준비

```bash
cd ~/vision-ai-study
source .venv/bin/activate
mkdir -p labs/day05
python -c "import cv2; print(cv2.__version__)"
```

### 단계 2. 예제 코드

`labs/day05/opencv_basics.py`를 만든다. Day 4의 합성 이미지를 다시 만들어 PNG로 저장한 뒤 OpenCV로 읽는다.

```python
"""Day 5: OpenCV 이미지 입출력과 기본 처리."""
from pathlib import Path

import cv2
import numpy as np

OUT = Path("data/day05")
H, W = 480, 640
GRAY_BGR = np.array([0.114, 0.587, 0.299], dtype=np.float32)  # BGR 순서 가중치


def make_sample() -> np.ndarray:
    """Day 4와 같은 합성 이미지. RGB 순서."""
    y, x = np.mgrid[0:H, 0:W]
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[..., 0] = x * 255 // (W - 1)
    img[..., 1] = y * 255 // (H - 1)
    img[..., 2] = 128
    img[100:200, 150:350] = (255, 255, 255)
    img[(x - 480) ** 2 + (y - 300) ** 2 < 60 ** 2] = (255, 0, 0)   # RGB 빨강
    return img


def demo_io(rgb: np.ndarray) -> np.ndarray:
    print("\n== 1. 입출력 ==")
    OUT.mkdir(parents=True, exist_ok=True)
    sample = OUT / "sample.png"
    assert cv2.imwrite(str(sample), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    bgr = cv2.imread(str(sample))                   # 기본: IMREAD_COLOR (BGR)
    if bgr is None:
        raise FileNotFoundError(sample)
    print("imread       :", bgr.shape, bgr.dtype, "| [300,480] =", bgr[300, 480])
    gray = cv2.imread(str(sample), cv2.IMREAD_GRAYSCALE)
    print("GRAYSCALE    :", gray.shape, gray.dtype)
    print("없는 파일    :", cv2.imread(str(OUT / "nope.png")))
    for q in (95, 30):
        p = OUT / f"sample_q{q}.jpg"
        cv2.imwrite(str(p), bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
        back = cv2.imread(str(p))
        err = np.abs(back.astype(np.int16) - bgr.astype(np.int16)).mean()
        print(f"JPEG q={q:<3}  : {p.stat().st_size:>7,} B | 평균 오차 {err:.2f}")
    print(f"PNG          : {sample.stat().st_size:>7,} B | 무손실")
    return bgr


def demo_channels(bgr: np.ndarray, rgb: np.ndarray) -> None:
    print("\n== 2. BGR와 RGB ==")
    print("읽은 BGR == RGB[..., ::-1] :", np.array_equal(bgr, rgb[..., ::-1]))
    conv = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    print("cvtColor == 슬라이싱 반전  :", np.array_equal(conv, bgr[..., ::-1]))
    print("연속 배열 여부:", conv.flags["C_CONTIGUOUS"], "(cvtColor) /",
          bgr[..., ::-1].flags["C_CONTIGUOUS"], "(반전 view)")
    print("원 중심 BGR", bgr[300, 480], "-> RGB", conv[300, 480])
    try:
        cv2.rectangle(bgr[..., ::-1], (0, 0), (10, 10), (0, 255, 0), 2)
        print("반전 view에 그리기: 오류 없음")
    except cv2.error:
        print("반전 view에 그리기: cv2.error")
    cv2.imwrite(str(OUT / "wrong_channels.png"), rgb)   # RGB를 그대로 저장: 색이 뒤바뀐다


def resize_max_side(img: np.ndarray, max_side: int) -> np.ndarray:
    """긴 변을 max_side에 맞추고 종횡비를 유지한다."""
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    flag = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=flag)


def demo_resize(bgr: np.ndarray) -> None:
    print("\n== 3. 리사이즈 ==")
    h, w = bgr.shape[:2]
    half = cv2.resize(bgr, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    print("dsize=(w,h)   :", half.shape, "<- shape은 (h,w,c)")
    scaled = cv2.resize(bgr, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
    print("fx=fy=0.5     :", scaled.shape, "| 같음:", np.array_equal(half, scaled))
    print("(h,w)로 넘기면:", cv2.resize(bgr, (h // 2, w // 2)).shape)
    print("긴 변 320     :", resize_max_side(bgr, 320).shape)

    yy, xx = np.indices((64, 64))
    checker = ((yy + xx) % 2 * 255).astype(np.uint8)     # 1픽셀 체스판
    for name, flag in [("NEAREST", cv2.INTER_NEAREST), ("LINEAR", cv2.INTER_LINEAR),
                       ("AREA", cv2.INTER_AREA)]:
        small = cv2.resize(checker, (16, 16), interpolation=flag)
        print(f"체스판 {name:<8} 평균 {small.mean():6.1f} | 고유값 {np.unique(small)}")


def demo_color(bgr: np.ndarray) -> tuple[int, int, int, int]:
    print("\n== 4. 색공간 ==")
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    manual = np.rint(bgr.astype(np.float32) @ GRAY_BGR).astype(np.uint8)
    diff = np.abs(gray.astype(np.int16) - manual.astype(np.int16)).max()
    print("GRAY         :", gray.shape, gray.dtype, "| Day 4 방식과 최대 차이:", diff)
    px = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)  # 파랑, 초록, 빨강(BGR)
    print("HSV(B,G,R)   :", cv2.cvtColor(px, cv2.COLOR_BGR2HSV)[0].tolist())

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = cv2.inRange(hsv, (0, 200, 100), (10, 255, 255))      # 빨강은 H가 양끝에 걸친다
    hi = cv2.inRange(hsv, (170, 200, 100), (180, 255, 255))
    mask = cv2.bitwise_or(lo, hi)
    direct = (bgr == (0, 0, 255)).all(axis=-1)
    print("mask         :", mask.shape, mask.dtype, np.unique(mask))
    print("빨강 픽셀    :", np.count_nonzero(mask), "| 직접 비교와 일치:", np.array_equal(mask > 0, direct))
    x, y, w, h = cv2.boundingRect(mask)
    print(f"boundingRect : x={x} y={y} w={w} h={h}")
    return x, y, x + w, y + h


def demo_draw(bgr: np.ndarray, box: tuple[int, int, int, int]) -> None:
    print("\n== 5. 그리기 ==")
    canvas = bgr.copy()                              # 원본은 보존
    x1, y1, x2, y2 = box
    green = (0, 255, 0)                              # BGR
    cv2.rectangle(canvas, (x1, y1), (x2 - 1, y2 - 1), green, 2)   # 끝점 포함이라 -1
    cv2.rectangle(canvas, (150, 100), (349, 199), (255, 0, 0), 2) # 흰 사각형: BGR 파랑

    label = "red circle 0.98"
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), base = cv2.getTextSize(label, font, 0.6, 1)
    top = max(y1 - th - base - 4, 0)
    cv2.rectangle(canvas, (x1, top), (x1 + tw + 4, y1), green, cv2.FILLED)
    cv2.putText(canvas, label, (x1 + 2, y1 - base - 2), font, 0.6, (0, 0, 0), 1, cv2.LINE_AA)

    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(canvas, (cx - 15, cy), (cx + 15, cy), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.line(canvas, (cx, cy - 15), (cx, cy + 15), (0, 255, 255), 1, cv2.LINE_AA)
    cv2.circle(canvas, (cx, cy), 4, (0, 255, 255), cv2.FILLED)

    print("원본과 메모리 공유:", np.shares_memory(canvas, bgr), "| 원본 변경됨:", not np.array_equal(canvas, bgr))
    cv2.imwrite(str(OUT / "annotated.png"), canvas)
    print(f"저장: {OUT}/annotated.png")


def demo_saturate(bgr: np.ndarray) -> None:
    print("\n== 6. 포화 연산 ==")
    wrap = bgr + 50                                           # numpy: 감긴다
    sat = cv2.add(bgr, np.full_like(bgr, 50))                 # OpenCV: 포화
    ref = np.clip(bgr.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    print("흰 픽셀 255+50: numpy", wrap[150, 200], "| cv2.add", sat[150, 200])
    print("cv2.add == clip 방식:", np.array_equal(sat, ref))


def preprocess(bgr: np.ndarray, size: int = 224) -> np.ndarray:
    """BGR uint8 -> 모델 입력 (1, 3, size, size) float32, 0~1. 종횡비는 무시한다."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR)
    x = rgb.astype(np.float32) / 255.0
    return np.ascontiguousarray(x.transpose(2, 0, 1))[None]


if __name__ == "__main__":
    rgb_img = make_sample()
    bgr_img = demo_io(rgb_img)
    demo_channels(bgr_img, rgb_img)
    demo_resize(bgr_img)
    box = demo_color(bgr_img)
    demo_draw(bgr_img, box)
    demo_saturate(bgr_img)
    x = preprocess(bgr_img)
    print("\n== 7. 전처리 ==")
    print("preprocess   :", x.shape, x.dtype, f"범위 {x.min():.1f}~{x.max():.1f}")
```

### 단계 3. 실행

```bash
python labs/day05/opencv_basics.py
open data/day05/annotated.png data/day05/wrong_channels.png
```

예상 출력(크기·오차 숫자는 환경마다 다르다):

```
== 1. 입출력 ==
imread       : (480, 640, 3) uint8 | [300,480] = [  0   0 255]
GRAYSCALE    : (480, 640) uint8
없는 파일    : None          (위쪽에 can't open/read file 경고가 stderr로 나올 수 있다)
JPEG q=95    : (수 KB~수십 KB) | 평균 오차 작음
JPEG q=30    : q=95보다 작은 용량 | 평균 오차 q=95보다 큼
PNG          : (수 KB~수십 KB) | 무손실

== 2. BGR와 RGB ==
읽은 BGR == RGB[..., ::-1] : True
cvtColor == 슬라이싱 반전  : True
연속 배열 여부: True (cvtColor) / False (반전 view)
원 중심 BGR [  0   0 255] -> RGB [255   0   0]
반전 view에 그리기: cv2.error

== 3. 리사이즈 ==
dsize=(w,h)   : (240, 320, 3) <- shape은 (h,w,c)
fx=fy=0.5     : (240, 320, 3) | 같음: True
(h,w)로 넘기면: (320, 240, 3)
긴 변 320     : (240, 320, 3)
체스판 NEAREST  평균    0.0 | 고유값 [0]
체스판 LINEAR   평균  127 근처 | 고유값 127 또는 128
체스판 AREA     평균  127 근처 | 고유값 127 또는 128

== 4. 색공간 ==
GRAY         : (480, 640) uint8 | Day 4 방식과 최대 차이: 0 또는 1
HSV(B,G,R)   : [[120, 255, 255], [60, 255, 255], [0, 255, 255]]
mask         : (480, 640) uint8 [  0 255]
빨강 픽셀    : 약 11,300 | 직접 비교와 일치: True
boundingRect : x=421 y=241 w=119 h=119

== 5. 그리기 ==
원본과 메모리 공유: False | 원본 변경됨: True
저장: data/day05/annotated.png

== 6. 포화 연산 ==
흰 픽셀 255+50: numpy [49 49 49] | cv2.add [255 255 255]
cv2.add == clip 방식: True

== 7. 전처리 ==
preprocess   : (1, 3, 224, 224) float32 범위 0.0~1.0
```

확인할 지점은 다음과 같다.

- `boundingRect`의 `(421, 241, 119, 119)`는 Day 4에서 `np.where`로 구한 박스(`x` 421~539, `y` 241~359)와 같다. `(x, y, w, h)` 형식이고, 끝점은 `x + w`로 미포함이라 그릴 때 `- 1`을 했다.
- 체스판 실험에서 `NEAREST`는 4픽셀 간격으로 한 점씩만 집어 전부 0이 되고, `AREA`는 평균이 유지된다. 원본의 평균 밝기를 잃지 않는다는 뜻이다.
- `wrong_channels.png`는 RGB 배열을 그대로 `imwrite`해서 빨간 원이 파랗게 보인다. 같은 버그를 모델 입력에서 내면 화면에는 안 보이고 정확도만 떨어진다.
- `annotated.png`에서 라벨 배경은 박스 위쪽에 붙고, 라벨 글자는 검정이다. 탐지 모델 후처리(Day 26)에서 이 패턴을 그대로 쓴다.

### 단계 4. 직접 바꿔 보기

1. **흰 사각형 찾기.** `cv2.inRange(hsv, (0, 0, 200), (180, 30, 255))`로 채도가 낮고 밝은 영역을 마스크로 만들고 `boundingRect`를 구한다. 합성 이미지의 흰 사각형 `img[100:200, 150:350]`과 같은 `(150, 100, 200, 100)`이 나와야 한다. `V` 하한을 100으로 낮추면 결과가 어떻게 바뀌는지 적는다.
2. **`draw_box` 함수.** `draw_box(img, box, label, color)` 함수를 만들어 빨간 원과 흰 사각형 두 개를 한 번에 표시한다. 박스가 이미지 위쪽 끝(`y1 < 라벨 높이`)에 붙어도 라벨이 잘리지 않게 처리하고, 결과를 `data/day05/annotated2.png`로 저장한다.

## 3. 확인 문제

**문제 1.** `(720, 1280, 3)` 이미지를 가로 640, 세로 360으로 줄이는 `cv2.resize` 호출을 쓰고, 결과 `shape`을 답하라.

<details><summary>답</summary>
`cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)`이고, `shape`은 `(360, 640, 3)`이다. 크기 인자는 `(w, h)`, `shape`은 `(h, w, c)`다. 축소이므로 `INTER_AREA`를 쓴다.
</details>

**문제 2.** `imread`로 읽은 배열에 `cv2.circle(img, (100, 100), 5, (255, 0, 0), -1)`을 호출하면 무슨 색 원이 그려지는가? 같은 이미지에 빨간 원을 그리려면 색 튜플을 어떻게 바꾸는가? 모델용으로 RGB로 바꾼 배열에 그린 뒤 `imwrite`하면 어떻게 되는가?

<details><summary>답</summary>
BGR 배열이므로 `(255, 0, 0)`은 파랑이다. 빨강은 `(0, 0, 255)`다. RGB 배열에 `(255, 0, 0)`으로 그리고 `imwrite`하면, `imwrite`가 배열을 BGR로 해석하므로 파랑으로 저장된다. 그림은 `imread`로 읽은 BGR 배열(또는 그 복사본)에 그리고, RGB 변환은 모델에 넣기 직전에만 한다.
</details>

**문제 3.** 1080p 프레임을 작은 모델 입력으로 줄이는데 `INTER_NEAREST`를 쓰면 어떤 문제가 생길 수 있는가? 대신 무엇을 쓰는가?

<details><summary>답</summary>
간격마다 한 픽셀만 복사하므로 1~2픽셀 두께의 선이나 작은 물체가 통째로 빠지거나 끊겨 앨리어싱이 생긴다. 모델이 보는 입력이 원본과 달라져 작은 객체 탐지 성능이 떨어진다. 축소에는 `INTER_AREA`(또는 품질과 속도 타협으로 `INTER_LINEAR`)를 쓴다. 확대에는 `INTER_LINEAR`나 `INTER_CUBIC`이 일반적이다.
</details>

## 4. 더 보기

- OpenCV 튜토리얼, 색공간 변환과 `inRange`(HSV 범위 설명 포함): https://docs.opencv.org/4.x/df/d9d/tutorial_py_colorspaces.html
- OpenCV 튜토리얼, 기본 그리기(`line`, `rectangle`, `circle`): https://docs.opencv.org/4.13.0/d3/d96/tutorial_basic_geometric_drawing.html
- OpenCV 레퍼런스, 이미지 읽기·쓰기 플래그(`IMREAD_*`, `IMWRITE_*`): https://docs.opencv.org/4.13.0/d8/d6a/group__imgcodecs__flags.html

## 5. 다음 시간

Day 6. OpenCV 2: 웹캠 캡처 루프와 FPS 측정. `cv2.VideoCapture`로 프레임을 읽는 루프 구조와 처리 시간을 재는 습관을 다룬다.
