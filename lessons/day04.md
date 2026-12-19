# Day 4. numpy 2: 인덱싱과 벡터화, 이미지는 배열

- 목표:
  - 슬라이싱·정수 배열 인덱싱·불리언 마스크로 이미지의 일부(ROI, 채널, 조건을 만족하는 픽셀)를 반복문 없이 다룬다.
  - 픽셀 단위 반복문을 벡터화 연산으로 바꾸고, 속도 차이를 직접 측정한다.
  - 이미지가 `(H, W, C)` 모양의 `uint8` 배열이라는 것과, 모델 입력(`float32`, `NCHW`)으로 바뀌는 과정을 이해한다.
- 예상 시간: 70분
- 준비물: 없음. Day 1의 `.venv`에 설치한 numpy와 opencv-python을 쓴다(PNG 저장에만 OpenCV를 쓴다). 내려받는 파일은 없고, 합성 이미지를 직접 만든다. 결과 PNG 3장은 합쳐서 1MB 미만이다. numpy는 BSD-3-Clause, opencv-python은 Apache-2.0으로 상용 가능하다.

## 1. 개념

### 1.1 세 가지 인덱싱

Day 3에서 view와 copy를 구분했다. 인덱싱 방식에 따라 어느 쪽이 되는지가 갈린다.

| 방식 | 예 | 읽기 결과 |
|---|---|---|
| 기본 슬라이싱 | `img[100:200, 150:350]` | view |
| 정수 배열(fancy) | `img[ys, xs]` | copy |
| 불리언 마스크 | `img[mask]` | copy |

- **ROI 자르기는 view다.** `img[y1:y2, x1:x2]`는 data 포인터와 shape만 바꾸고 데이터를 복사하지 않는다. strides는 원본과 같다(행 간격 1,920바이트). C에서 `base + y1*stride + x1*3`으로 포인터를 옮겨 부분 영역을 가리키는 것과 같다. 그래서 ROI를 수정하면 원본이 바뀐다.
- **인덱스 순서는 `[y, x]`다.** 이미지는 행(세로)이 먼저다. 원점은 좌상단이고 y는 아래로 늘어난다. `shape`도 `(H, W, C)` 순이다. 반면 OpenCV의 점 좌표나 `cv2.resize`의 크기 인자는 `(x, y)`, `(w, h)` 순이라 헷갈리기 쉽다. Day 5에서 다시 만난다.
- **정수 배열 인덱싱은 짝을 지어 고른다.** `img[ys, xs]`는 `ys[i], xs[i]`를 한 쌍으로 하는 점들의 픽셀을 모은다. `ys`와 `xs`의 길이가 같아야 하고, 결과는 `(점 개수, 3)`이다. 격자(모든 y × 모든 x)가 필요하면 `img[np.ix_(ys, xs)]`를 쓴다.
- **불리언 마스크는 읽을 때는 복사, 쓸 때는 원본 수정이다.** `a = img[mask]`는 복사본이지만 `img[mask] = 값`은 원본의 해당 위치에 쓴다. 대입은 `__setitem__`이므로 원본을 직접 건드린다.
- `np.where(mask)`는 조건을 만족하는 위치의 좌표 배열(`ys`, `xs`)을 돌려준다. 이 좌표로 경계 박스를 구할 수 있고, 이후 탐지 후처리에서 자주 쓰는 패턴이다. 인자 세 개짜리 `np.where(cond, a, b)`는 삼항 연산자(`cond ? a : b`)의 배열판이다.

### 1.2 벡터화는 루프를 인터프리터 밖으로 내리는 것이다

파이썬의 이중 `for`는 한 픽셀마다 바이트코드 해석, 객체 생성, 타입 검사를 거친다. 같은 일을 numpy 연산 한 줄로 쓰면 루프는 C로 컴파일된 내부 루프(ufunc)가 돌고, 연속 메모리를 SIMD로 처리할 수 있다. 직접 짠 C++ 루프와 비슷한 속도에 가까워진다고 보면 된다.

- 480x640 이미지는 307,200픽셀이다. 파이썬 루프로 픽셀을 하나씩 처리하면 초 단위, 벡터화하면 밀리초 단위다. 수백 배 이상 차이 나는 것이 보통이다.
- 벡터화의 대가는 **임시 배열**이다. `a * b + c`는 `a * b` 결과를 담을 중간 배열을 하나 할당한다. 1080p `float32` 3채널 배열은 약 25MB(1920x1080x3x4)이므로 표현식이 길면 임시 버퍼가 쌓인다. 필요하면 `+=` 같은 in-place 연산이나 `out=` 인자를 쓴다.
- 반복문이 필요 없다는 뜻은 아니다. 픽셀 단위가 아니라 프레임 단위 루프(Day 6)는 당연히 파이썬에서 돈다. 벡터화 대상은 "배열 전체에 같은 연산을 적용하는" 안쪽 루프다.

### 1.3 이미지는 `(H, W, C)`의 `uint8` 배열이다

- 컬러 이미지는 `(H, W, 3)`, 흑백은 `(H, W)`다. 값은 0~255의 `uint8`이다. 640x480 컬러는 921,600바이트(Day 2, 3에서 본 값)다.
- 채널 순서는 라이브러리마다 다르다. OpenCV가 읽은 이미지는 **BGR**, PIL이나 대부분의 PyTorch 모델은 **RGB**를 기대한다. 이 단원의 합성 이미지는 RGB 순서로 만든다. 채널 순서를 틀리면 오류 없이 색만 이상해지고 정확도가 조용히 떨어지므로, 데이터가 어느 순서인지 코드에 주석으로 남기는 습관을 들인다.
- `uint8`은 연산에서 조용히 감긴다(Day 3). 밝기를 더할 때는 넓은 타입으로 올려 계산하고 `np.clip`으로 0~255에 맞춘 뒤 `uint8`로 되돌린다. `float32`를 `uint8`로 `astype`하면 **반올림이 아니라 소수점 버림**이다. 필요하면 `np.rint`를 먼저 적용한다. 참고로 NumPy 2에서는 `uint8` 범위를 벗어나는 파이썬 정수(예: `img + 300`)를 더하면 `OverflowError`가 나지만, 범위 안의 값(`img + 50`)은 감기는 연산이 그대로 통과한다.
- 모델 입력 전처리는 이 흐름의 반복이다. 이후 단원에서 계속 쓴다.

```
HWC uint8 (BGR) -> RGB로 교환 -> float32로 변환 후 /255 -> 평균·표준편차로 정규화 -> CHW로 transpose -> 앞에 배치 축 추가 (1, C, H, W)
```

- 그레이스케일은 채널의 가중합이다. 사람의 시각 민감도를 반영한 BT.601 가중치 `0.299 R + 0.587 G + 0.114 B`를 쓴다. 가중합을 `(H, W, 3) @ (3,)` 행렬곱 한 번으로 쓸 수 있다. 마지막 축에서 내적을 하는 연산이다.

## 2. 실습

### 단계 1. 디렉터리 준비

```bash
cd ~/vision-ai-study
source .venv/bin/activate
mkdir -p labs/day04
```

### 단계 2. 예제 코드

`labs/day04/image_as_array.py`를 만든다.

```python
"""Day 4: 이미지는 배열. 인덱싱, 벡터화, 표현 형식."""
import time
from pathlib import Path

import cv2
import numpy as np

H, W = 480, 640
GRAY_W = np.array([0.299, 0.587, 0.114], dtype=np.float32)  # RGB 순서 가중치(BT.601)


def make_image() -> np.ndarray:
    """RGB 순서의 합성 이미지: 그라디언트 배경 + 흰 사각형 + 빨간 원."""
    y, x = np.mgrid[0:H, 0:W]
    img = np.empty((H, W, 3), dtype=np.uint8)
    img[..., 0] = x * 255 // (W - 1)   # R: 왼쪽에서 오른쪽으로 증가
    img[..., 1] = y * 255 // (H - 1)   # G: 위에서 아래로 증가
    img[..., 2] = 128                  # B: 고정
    img[100:200, 150:350] = (255, 255, 255)          # 슬라이스에 (3,)을 브로드캐스트
    circle = (x - 480) ** 2 + (y - 300) ** 2 < 60 ** 2
    img[circle] = (255, 0, 0)                        # 마스크 대입은 원본에 쓴다
    return img


def demo_indexing(img: np.ndarray) -> None:
    print("\n== 1. 인덱싱 ==")
    print("img[0, 0]    =", img[0, 0], "| img[-1, -1] =", img[-1, -1])
    roi = img[100:200, 150:350]
    print("roi          :", roi.shape, roi.strides, "공유:", np.shares_memory(img, roi))
    red = img[..., 0]
    print("R 채널       :", red.shape, red.strides, "C연속:", red.flags["C_CONTIGUOUS"])
    ys = np.array([0, 100, 479])
    xs = np.array([0, 150, 639])
    print("img[ys, xs]  :", img[ys, xs].shape, "(점 3개의 픽셀)")
    print("img[np.ix_]  :", img[np.ix_(ys, xs)].shape, "(3x3 격자)")

    mask = (img == (255, 0, 0)).all(axis=-1)         # (H, W) bool
    py, px = np.where(mask)
    print(f"빨간 픽셀 수 : {py.size} | 박스 x: {px.min()} {px.max()} y: {py.min()} {py.max()}")
    print("roi 평균(RGB):", roi.mean(axis=(0, 1)))


def gray_loop(img: np.ndarray) -> np.ndarray:
    out = np.empty((H, W), dtype=np.float32)
    for y in range(H):
        for x in range(W):
            r, g, b = img[y, x]
            out[y, x] = 0.299 * r + 0.587 * g + 0.114 * b
    return out


def gray_vec(img: np.ndarray) -> np.ndarray:
    return img.astype(np.float32) @ GRAY_W           # (H,W,3) @ (3,) -> (H,W)


def demo_vectorize(img: np.ndarray) -> None:
    print("\n== 2. 벡터화 ==")
    t0 = time.perf_counter()
    g_loop = gray_loop(img)
    t_loop = time.perf_counter() - t0

    times = []
    for _ in range(20):                              # 짧은 연산은 반복해서 최솟값을 쓴다
        t0 = time.perf_counter()
        g_vec = gray_vec(img)
        times.append(time.perf_counter() - t0)
    t_vec = min(times)
    print(f"루프 {t_loop:.2f}s | 벡터화 {t_vec * 1000:.2f}ms | 배율 {t_loop / t_vec:.0f}x")
    print("결과 일치:", np.allclose(g_loop, g_vec, atol=1e-3))


def adjust(img: np.ndarray, alpha: float = 1.0, beta: float = 0.0) -> np.ndarray:
    """대비(alpha)와 밝기(beta) 조정. 넓은 타입으로 계산하고 포화시킨다."""
    out = (img.astype(np.float32) - 128.0) * alpha + 128.0 + beta
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def demo_uint8(img: np.ndarray) -> None:
    print("\n== 3. uint8 포화 ==")
    bad = img + 50                                   # uint8 그대로 더함: 감긴다
    good = np.clip(img.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    print("img + 50     : dtype =", bad.dtype, "| 달라진 원소 수:", np.count_nonzero(bad != good))
    print("흰 픽셀 255+50 ->", bad[150, 200], "(정상이면 [255 255 255])")
    v = np.array([0.9, 1.5, 254.6], dtype=np.float32)
    print("astype 단순 변환:", v.astype(np.uint8), "| rint 후 변환:", np.rint(v).astype(np.uint8))
    out = adjust(img, alpha=1.5, beta=-20)
    print("contrast 1.5 : dtype =", out.dtype, "범위 =", f"{out.min()}~{out.max()}")


def demo_layout(img: np.ndarray, out_dir: Path) -> None:
    print("\n== 4. 표현 형식 ==")
    x = img.astype(np.float32) / 255.0
    nchw = np.ascontiguousarray(x.transpose(2, 0, 1))[None]   # (1, 3, H, W)
    print(f"HWC uint8    : {img.shape} {img.nbytes:,} B")
    print(f"NCHW float32 : {nchw.shape} {nchw.nbytes:,} B")

    bgr = np.ascontiguousarray(img[..., ::-1])       # RGB -> BGR. cv2에는 연속 배열을 넘긴다
    print("RGB[0,0]", img[0, 0], "-> BGR[0,0]", bgr[0, 0])

    gray = np.rint(gray_vec(img)).astype(np.uint8)
    binary = np.where(gray > 128, 255, 0).astype(np.uint8)   # np.where는 int64를 주므로 uint8로 되돌린다
    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / "rgb.png"), bgr)       # cv2는 BGR을 기대한다
    cv2.imwrite(str(out_dir / "gray.png"), gray)
    cv2.imwrite(str(out_dir / "binary.png"), binary)
    print(f"저장: {out_dir}/ (rgb.png, gray.png, binary.png)")


if __name__ == "__main__":
    image = make_image()
    demo_indexing(image)
    demo_vectorize(image)
    demo_uint8(image)
    demo_layout(image, Path("data/day04"))
```

### 단계 3. 실행

저장소 루트에서 실행한다(`data/`는 `.gitignore`에 이미 들어 있다).

```bash
python labs/day04/image_as_array.py
open data/day04/rgb.png
```

예상 출력(속도와 일부 숫자는 환경마다 다르다):

```
== 1. 인덱싱 ==
img[0, 0]    = [  0   0 128] | img[-1, -1] = [255 255 128]
roi          : (100, 200, 3) (1920, 3, 1) 공유: True
R 채널       : (480, 640) (1920, 3) C연속: False
img[ys, xs]  : (3, 3) (점 3개의 픽셀)
img[np.ix_]  : (3, 3, 3) (3x3 격자)
빨간 픽셀 수 : 약 11,300 | 박스 x: 421 539 y: 241 359
roi 평균(RGB): [255. 255. 255.]

== 2. 벡터화 ==
루프 0.8s 안팎 | 벡터화 1ms 안팎 | 배율 수백~수천 x
결과 일치: True

== 3. uint8 포화 ==
img + 50     : dtype = uint8 | 달라진 원소 수: 약 19만
흰 픽셀 255+50 -> [49 49 49] (정상이면 [255 255 255])
astype 단순 변환: [  0   1 254] | rint 후 변환: [  1   2 255]
contrast 1.5 : dtype = uint8 범위 = 0~255

== 4. 표현 형식 ==
HWC uint8    : (480, 640, 3) 921,600 B
NCHW float32 : (1, 3, 480, 640) 3,686,400 B
RGB[0,0] [  0   0 128] -> BGR[0,0] [128   0   0]
저장: data/day04/ (rgb.png, gray.png, binary.png)
```

확인할 지점은 다음과 같다.

- ROI의 strides가 원본과 같은 `(1920, 3, 1)`이고 메모리를 공유한다. 포인터와 shape만 바뀐 것이다.
- R 채널 `img[..., 0]`은 strides가 `(1920, 3)`이라 3바이트씩 건너뛰며 읽는다. 연속이 아니다. 채널 한 장만 자주 쓸 때는 `ascontiguousarray` 복사가 이득일 수 있다.
- 흰 픽셀 255에 50을 더하면 305가 아니라 49다. 밝은 영역이 어둡게 뒤집히는 이 버그는 눈으로 보면 바로 드러난다. `rgb.png`와 같은 연산을 `bad` 배열로 저장해서 비교해 봐도 좋다.
- 루프 버전과 벡터화 버전의 결과가 `allclose`로 일치한다. 한쪽은 `float64`, 다른 쪽은 `float32`로 계산하므로 `==`가 아니라 `allclose`를 쓴다(Day 3의 float 비교 원칙).
- `binary.png`에서 밝은 영역(흰 사각형, 오른쪽 아래의 밝은 그라디언트)만 흰색으로 남는다.

### 단계 4. 직접 바꿔 보기

1. **알파 블렌딩.** `alpha = np.linspace(0, 1, W, dtype=np.float32)[None, :, None]`(shape `(1, W, 1)`)을 만들어 `img`와 반전 이미지 `255 - img`를 `alpha * a + (1 - alpha) * b`로 섞는다. 왼쪽은 원본, 오른쪽은 반전으로 서서히 바뀌어야 한다. 결과는 `uint8`로 되돌려 `data/day04/blend.png`로 저장하고, 브로드캐스트 결과 shape이 `(H, W, 3)`인지 확인한다.
2. **히스토그램과 임계값.** `np.bincount(gray.ravel(), minlength=256)`으로 밝기 히스토그램을 만들고 합이 307,200인지, 가장 많은 밝기 값이 무엇인지(`argmax`) 확인한다. 이어서 `gray > t`의 `t`를 50, 128, 200으로 바꿔 흰 픽셀 개수(`np.count_nonzero`)가 어떻게 변하는지 표로 적는다.

## 3. 확인 문제

**문제 1.** 1920x1080 RGB `uint8` 프레임 한 장의 바이트 수는? 이를 `float32` `NCHW`로 바꿔 배치 8장을 만들면 몇 바이트인가?

<details><summary>답</summary>
`1920 x 1080 x 3 = 6,220,800` 바이트(약 5.9MiB)다. `float32`는 요소당 4바이트이므로 한 장이 24,883,200바이트이고, 배치 8장은 `8 x 3 x 1080 x 1920 x 4 = 199,065,600` 바이트(약 190MiB)다. 같은 이미지가 `uint8`에서 `float32`로 가면 4배가 된다.
</details>

**문제 2.** 박스 `(x1, y1, x2, y2) = (50, 100, 200, 220)`을 `(480, 640, 3)` 이미지에서 잘라내는 식과 결과 shape은? 결과를 수정하면 원본이 바뀌는가?

<details><summary>답</summary>
`img[100:220, 50:200]`이고 shape은 `(120, 150, 3)`이다. 인덱스 순서가 `[y, x]`임에 주의한다. 기본 슬라이싱이므로 view이고, 수정하면 원본이 바뀐다. 원본을 보존해야 하면 `.copy()`를 붙인다.
</details>

**문제 3.** `a = np.array([250, 10], dtype=np.uint8)`일 때 `a - 20`의 결과는? 0 아래로 내려가지 않게(포화) 하려면?

<details><summary>답</summary>
`[230, 246]`이다. 10에서 20을 빼면 -10이 아니라 256을 더해 감긴 246이 된다. 포화시키려면 `np.clip(a.astype(np.int16) - 20, 0, 255).astype(np.uint8)`로 `[230, 0]`을 얻는다. OpenCV의 `cv2.add`, `cv2.subtract`는 `uint8`에서 처음부터 포화 연산이다. 차이는 Day 5에서 확인한다.
</details>

## 4. 더 보기

- NumPy 인덱싱 공식 설명(기본·고급 인덱싱, 불리언 마스크): https://numpy.org/doc/stable/user/basics.indexing.html
- NumPy ufunc 레퍼런스(요소별 연산, `out=`, 브로드캐스팅): https://numpy.org/doc/stable/reference/ufuncs.html
- NEP 50, 파이썬 스칼라와 타입 승격 규칙(NumPy 2의 `uint8 + 정수` 동작 근거): https://numpy.org/neps/nep-0050-scalar-promotion.html

## 5. 다음 시간

Day 5. OpenCV 1: 이미지 입출력과 기본 처리. BGR/RGB, 리사이즈, 색공간 변환, 도형·텍스트 그리기를 다룬다.
