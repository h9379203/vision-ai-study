# Day 3. numpy 1: ndarray와 브로드캐스팅

- 목표:
  - ndarray가 "데이터 버퍼 + dtype·shape·strides"라는 것을 C 배열의 주소 계산식과 연결해 이해한다.
  - 전치·슬라이싱·reshape이 언제 복사 없이 strides만 바꾸는 view이고, 언제 복사가 일어나는지 구분한다.
  - 브로드캐스팅 규칙을 익히고, 이미지 채널 정규화와 쌍별 거리 계산에 쓴다.
- 예상 시간: 70분
- 준비물: 없음(Day 1의 `.venv`에 설치한 numpy 사용). 내려받는 데이터나 모델은 없다. numpy 라이선스는 BSD-3-Clause로 상용 가능하다.

## 1. 개념

### 1.1 ndarray는 포인터와 메타데이터다

ndarray는 연속된 바이트 버퍼 하나와 그것을 해석하는 메타데이터로 이루어진다. C++로 쓰면 대략 이런 구조체다.

```cpp
struct NdArray {
    char*     data;        // 첫 요소의 주소
    int       ndim;
    ptrdiff_t shape[ndim];   // 축별 요소 개수
    ptrdiff_t strides[ndim]; // 축별로 다음 요소까지 건너뛰는 "바이트" 수
    DType     dtype;         // 요소 한 개의 해석 방법 (itemsize 포함)
};
```

`a[i, j, k]`의 주소는 다음과 같다.

```
addr = data + i*strides[0] + j*strides[1] + k*strides[2]
```

C에서 `float img[H][W][3]`의 `img[i][j][k]`를 컴파일러가 `base + (i*W*3 + j*3 + k)*sizeof(float)`로 바꾸는 것과 같은 계산이다. 다른 점은 이 stride 값이 컴파일 타임 상수가 아니라 런타임 필드라는 것이다. C++23의 `std::mdspan`에 `layout_stride`를 준 것과 비슷하다. 이 한 가지 때문에 전치, 역순, 건너뛰기 같은 연산이 데이터 이동 없이 메타데이터 수정만으로 끝난다.

예를 들어 `(480, 640, 3)` `uint8` 이미지의 strides는 `(1920, 3, 1)`이다. 한 행이 640x3 = 1,920바이트, 한 픽셀이 3바이트, 채널 간격이 1바이트다. 이 값은 Day 2에서 계산한 프레임 크기 921,600바이트와 같은 맥락이다.

주의할 점은 strides가 요소 개수가 아니라 **바이트** 단위라는 것이다. C 포인터 산술은 요소 단위로 움직이지만, numpy는 `char*` 산술과 같다.

### 1.2 dtype

dtype은 요소 하나의 크기와 해석 방법이다.

| dtype | 크기 | 이 과정에서 쓰는 곳 |
|---|---|---|
| `uint8` | 1바이트 | 카메라·이미지 파일의 픽셀 |
| `int32`, `int64` | 4, 8 | 인덱스, 클래스 번호. 파이썬 정수 리스트의 기본은 `int64` |
| `float32` | 4 | 모델 입력, 가중치 |
| `float64` | 8 | 파이썬 실수 리스트의 기본. 딥러닝에서는 대개 불필요하다 |

- 연산 결과의 dtype은 두 피연산자의 타입 승격 규칙으로 정해진다. `uint8 + int8`은 두 범위를 모두 담는 `int16`이 된다.
- **정수 오버플로는 조용히 감긴다.** `uint8`의 `200 + 100`은 44다. C의 unsigned 오버플로와 같다. 이미지 밝기를 올릴 때 가장 흔한 버그이므로, 계산 전에 `astype(np.int16)`이나 `float32`로 넓히고, 끝에 `np.clip(...).astype(np.uint8)`로 되돌린다.
- `float32`의 유효숫자는 약 7자리(`eps` ≈ 1.2e-7)다. 이후 PyTorch(Day 9)와 ONNX(Day 51~52) 결과를 비교할 때 "완전히 같음"이 아니라 `allclose`로 판단하는 근거가 된다.

### 1.3 view와 copy

배열 연산은 결과가 원본 버퍼를 공유하는 **view**이거나 새 버퍼를 할당하는 **copy**다. C++의 `std::span`/`string_view`와 값 복사의 차이로 보면 된다.

| 연산 | 결과 | 이유 |
|---|---|---|
| 기본 슬라이싱 `a[:, 1:3]`, `a[::2]`, `a[::-1]` | view | data 포인터 이동 + shape·strides 수정 |
| 전치 `a.T`, `transpose` | view | shape·strides 항목을 맞바꿈 |
| `reshape` | 가능하면 view, 불가능하면 copy | 기존 strides로 표현할 수 없는 모양이면 복사 |
| 정수 배열 인덱싱 `a[[0, 2]]`, 불리언 마스크 `a[a > 5]` | copy | 선택된 요소가 일정한 stride로 놓이지 않는다 |
| `a.copy()`, `astype(...)` | copy | 명시적 복사. `astype`은 dtype이 같아도 기본은 복사한다 |

view를 수정하면 원본이 바뀐다. 의도하지 않은 별칭(aliasing)이 생기는 것이 numpy의 대표적인 버그 원인이다. 공유 여부는 `np.shares_memory(a, b)`로 확인한다.

### 1.4 연속성(contiguity)

C 순서(row-major)로 빈틈없이 놓인 배열이 `C_CONTIGUOUS`다. 전치한 배열은 strides가 뒤바뀌어 C 연속이 아니고, 이 경우 열 방향으로 읽으면 캐시 미스가 늘어난다. 행렬 순회 순서가 성능을 바꾸는 C++ 경험과 같다.

- 비연속 배열은 OpenCV 그리기 함수나 C/C++ 확장에 넘길 때 오류가 나거나 내부에서 복사가 일어날 수 있다. 이럴 때 `np.ascontiguousarray(a)`로 연속 복사본을 만든다.
- BGR→RGB 변환을 `img[:, :, ::-1]`로 하면 복사 없이 view가 되지만 strides의 마지막 값이 -1이 되어 비연속이다. Day 5에서 이 점을 다시 만난다.
- 이미지 `HWC`를 모델 입력 `CHW`로 바꾸는 `transpose(2, 0, 1)`도 view이므로, 모델에 넘기기 전에 `ascontiguousarray`를 하는 것이 안전한 습관이다.

`np.lib.stride_tricks.as_strided`는 strides를 직접 지정하게 해 주지만 범위 검사가 없다. 포인터 캐스트와 같으므로 쓰지 않는다. 슬라이딩 윈도우가 필요하면 안전한 `sliding_window_view`를 쓴다.

### 1.5 브로드캐스팅

shape이 다른 두 배열의 연산을 정의하는 규칙이다.

1. 두 shape을 **오른쪽 끝**에 맞춰 정렬하고, 부족한 앞쪽 축은 크기 1로 본다.
2. 각 축에서 크기가 같거나, 한쪽이 1이면 호환이다. 아니면 `ValueError`다.
3. 결과 축 크기는 둘 중 큰 쪽이다.

구현 관점에서는 크기 1인 축의 stride를 **0**으로 두는 것이다. 같은 요소를 계속 가리키므로 메모리 복사가 없다. 다음 C++ 루프와 같다.

```cpp
for (i) for (j) out[i][j] = a[i][j] + b[j];   // b는 i가 바뀌어도 같은 위치를 읽는다
```

`(480, 640, 3) - (3,)`은 오른쪽 정렬로 `(480, 640, 3)`과 `(1, 1, 3)`이 되어 채널마다 다른 값을 빼는 연산이 된다. `(N, 1, 2) - (1, M, 2)`는 `(N, M, 2)`가 되어 모든 쌍의 차이를 만든다. Day 23의 NMS에서 IoU를 반복문 없이 계산할 때 이 형태를 쓴다. 중간 결과는 실제로 `(N, M, 2)` 크기의 메모리를 쓰므로, N과 M이 크면 메모리가 늘어난다는 점은 기억해 둔다.

## 2. 실습

### 단계 1. 디렉터리 준비

```bash
cd ~/vision-ai-study
source .venv/bin/activate
mkdir -p labs/day03
python -c "import numpy; print(numpy.__version__)"
```

### 단계 2. 예제 코드

`labs/day03/ndarray_layout.py`를 만든다.

```python
"""Day 3: ndarray의 dtype, shape, strides와 브로드캐스팅."""
import numpy as np


def describe(name: str, a: np.ndarray) -> None:
    print(f"{name:10} shape={a.shape} dtype={a.dtype} itemsize={a.itemsize} "
          f"strides={a.strides} nbytes={a.nbytes} "
          f"C={a.flags['C_CONTIGUOUS']} F={a.flags['F_CONTIGUOUS']}")


def demo_layout() -> None:
    print("\n== 1. 메모리 배치 ==")
    img = np.zeros((480, 640, 3), dtype=np.uint8)
    describe("img", img)
    a = np.arange(12, dtype=np.int32).reshape(3, 4)
    describe("a", a)
    describe("a.T", a.T)
    describe("a[:, ::2]", a[:, ::2])
    describe("a[::-1]", a[::-1])
    describe("fortran", np.asfortranarray(a))

    # a[i, j]의 주소가 data + i*strides[0] + j*strides[1]인지 직접 확인한다.
    base = a.ctypes.data
    for i, j in [(0, 0), (1, 2), (2, 3)]:
        offset = i * a.strides[0] + j * a.strides[1]
        actual = a[i, j:j + 1].ctypes.data - base
        print(f"a[{i},{j}] 계산한 오프셋={offset:3d}  실제={actual:3d}")

    print("a.ravel('K')  :", a.ravel(order="K"))     # 메모리 순서 그대로
    print("a.T.ravel('K'):", a.T.ravel(order="K"))   # 전치해도 메모리 순서는 같다
    print("a.T.ravel('C'):", a.T.ravel(order="C"))   # 논리 순서(행 우선)로 읽으면 복사


def demo_dtype() -> None:
    print("\n== 2. dtype ==")
    print("기본 정수:", np.array([1, 2]).dtype, "| 기본 실수:", np.array([1.0]).dtype)
    x = np.array([200], dtype=np.uint8)
    print("uint8 200+100        =", (x + np.uint8(100))[0], "(감김)")
    print("int16으로 넓힌 후    =", (x.astype(np.int16) + 100)[0])
    print("clip 후 uint8        =", np.clip(x.astype(np.int16) + 100, 0, 255).astype(np.uint8)[0])
    u = np.ones(1, dtype=np.uint8) + np.ones(1, dtype=np.int8)
    print("uint8 배열 + int8 배열 ->", u.dtype)
    print("uint8 배열 * 0.5       ->", (x * 0.5).dtype)
    print("float32 0.1+0.2 =", np.float32(0.1) + np.float32(0.2),
          "| float64 0.1+0.2 =", np.float64(0.1) + np.float64(0.2))
    print("float32 eps =", np.finfo(np.float32).eps, "| uint8 max =", np.iinfo(np.uint8).max)


def demo_view_copy() -> None:
    print("\n== 3. view와 copy ==")
    a = np.arange(12).reshape(3, 4)
    v = a[:, 1:3]
    v[0, 0] = 100
    print("슬라이스 수정이 원본에 보임:", a[0, 1] == 100, "| 메모리 공유:", np.shares_memory(a, v))
    print("정수 배열 인덱싱 공유:", np.shares_memory(a, a[[0, 2]]))
    print("불리언 마스크 공유   :", np.shares_memory(a, a[a > 5]))
    print("a.T 공유             :", np.shares_memory(a, a.T))
    print("a.reshape(4,3) 공유  :", np.shares_memory(a, a.reshape(4, 3)))
    print("a.T.reshape(12) 공유 :", np.shares_memory(a, a.T.reshape(12)))
    b = a.copy()
    b[0, 0] = -1
    print("copy 후 원본 유지:", a[0, 0] != -1)


def demo_broadcast() -> None:
    print("\n== 4. 브로드캐스팅 ==")
    a = np.arange(6).reshape(2, 3)
    print("(2,3)+(3,)  ->", (a + np.array([10, 20, 30])).tolist())
    print("(2,3)+(2,1) ->", (a + np.array([[100], [200]])).tolist())
    print("(4,1)+(3,)  ->", (np.zeros((4, 1)) + np.zeros(3)).shape)
    try:
        np.zeros((2, 3)) + np.zeros(2)
    except ValueError as e:
        print("(2,3)+(2,)  실패:", e)

    # 크기 1인 축의 stride가 0이 되는 모습
    w = np.broadcast_to(np.array([1.0, 2.0, 3.0], dtype=np.float32), (480, 3))
    print("broadcast_to strides:", w.strides, "(축 0이 0 -> 같은 12바이트를 480번 읽는다)")

    # 이미지 채널별 정규화 (ImageNet 평균·표준편차, RGB 순서 가정)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    x = (img.astype(np.float32) / 255.0 - mean) / std
    print("정규화:", x.shape, x.dtype, "채널별 평균:", x.mean(axis=(0, 1)).round(2))
    chw = np.ascontiguousarray(x.transpose(2, 0, 1))
    print("HWC->CHW:", chw.shape, "strides:", chw.strides)

    # 모든 점 쌍의 거리: (5,1,2) - (1,5,2) -> (5,5,2)
    p = rng.random((5, 2))
    d = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(axis=-1))
    print("쌍별 거리 행렬:", d.shape, "| 대각선이 0:", np.allclose(np.diag(d), 0))


if __name__ == "__main__":
    demo_layout()
    demo_dtype()
    demo_view_copy()
    demo_broadcast()
```

### 단계 3. 실행

```bash
python labs/day03/ndarray_layout.py
```

예상 출력(NumPy 2.x 기준, 숫자 표기와 공백은 조금 다를 수 있다):

```
== 1. 메모리 배치 ==
img        shape=(480, 640, 3) dtype=uint8 itemsize=1 strides=(1920, 3, 1) nbytes=921600 C=True F=False
a          shape=(3, 4) dtype=int32 itemsize=4 strides=(16, 4) nbytes=48 C=True F=False
a.T        shape=(4, 3) dtype=int32 itemsize=4 strides=(4, 16) nbytes=48 C=False F=True
a[:, ::2]  shape=(3, 2) dtype=int32 itemsize=4 strides=(16, 8) nbytes=24 C=False F=False
a[::-1]    shape=(3, 4) dtype=int32 itemsize=4 strides=(-16, 4) nbytes=48 C=False F=False
fortran    shape=(3, 4) dtype=int32 itemsize=4 strides=(4, 12) nbytes=48 C=False F=True
a[0,0] 계산한 오프셋=  0  실제=  0
a[1,2] 계산한 오프셋= 24  실제= 24
a[2,3] 계산한 오프셋= 44  실제= 44
a.ravel('K')  : [ 0  1  2  3  4  5  6  7  8  9 10 11]
a.T.ravel('K'): [ 0  1  2  3  4  5  6  7  8  9 10 11]
a.T.ravel('C'): [ 0  4  8  1  5  9  2  6 10  3  7 11]

== 2. dtype ==
기본 정수: int64 | 기본 실수: float64
uint8 200+100        = 44 (감김)
int16으로 넓힌 후    = 300
clip 후 uint8        = 255
uint8 배열 + int8 배열 -> int16
uint8 배열 * 0.5       -> float64
float32 0.1+0.2 = 0.3 | float64 0.1+0.2 = 0.30000000000000004
float32 eps = 1.1920929e-07 | uint8 max = 255

== 3. view와 copy ==
슬라이스 수정이 원본에 보임: True | 메모리 공유: True
정수 배열 인덱싱 공유: False
불리언 마스크 공유   : False
a.T 공유             : True
a.reshape(4,3) 공유  : True
a.T.reshape(12) 공유 : False
copy 후 원본 유지: True

== 4. 브로드캐스팅 ==
(2,3)+(3,)  -> [[10, 21, 32], [13, 24, 35]]
(2,3)+(2,1) -> [[100, 101, 102], [203, 204, 205]]
(4,1)+(3,)  -> (4, 3)
(2,3)+(2,)  실패: operands could not be broadcast together with shapes (2,3) (2,) 
broadcast_to strides: (0, 4) (축 0이 0 -> 같은 12바이트를 480번 읽는다)
정규화: (480, 640, 3) float32 채널별 평균: [0.07 0.2  0.42]
HWC->CHW: (3, 480, 640) strides: (1228800, 2560, 4)
쌍별 거리 행렬: (5, 5) | 대각선이 0: True
```

확인할 지점은 다음과 같다.

- `a.T`의 strides가 `(16, 4)`에서 `(4, 16)`으로 바뀌었다. 데이터는 그대로이고, `a.T.ravel('K')`가 원래 메모리 순서를 그대로 내놓는 것이 그 증거다.
- `a[::-1]`의 stride가 음수다. data 포인터가 마지막 행으로 옮겨 가고 거꾸로 걷는다. 포인터를 뒤에서 앞으로 순회하는 것과 같다.
- 오프셋 계산식과 실제 주소 차이가 일치한다. `a[i, j]`는 곱셈 한두 번의 주소 계산일 뿐이다.
- `a.T.reshape(12)`만 복사가 된다. 전치된 배열의 논리 순서는 메모리 순서와 달라 한 줄의 stride로 표현할 수 없기 때문이다.
- 크기 1 축을 확장해도 `broadcast_to`의 strides 첫 값이 0이다. 480x3 `float32`(5,760바이트)를 만든 것이 아니라 12바이트를 반복해서 읽는다.

### 단계 4. 직접 바꿔 보기

1. 같은 파일에 새 함수를 만들어 `(480, 640, 3)` `uint8` 이미지 `img`에 대해 `rgb = img[:, :, ::-1]`의 shape, strides, `C_CONTIGUOUS`를 출력하고 `np.shares_memory(img, rgb)`를 확인한다. 이어서 `np.ascontiguousarray(rgb)`의 strides와 공유 여부를 출력해 어떻게 달라지는지 비교한다. Day 5에서 BGR→RGB를 다룰 때 이 결과를 쓴다.
2. 박스 배열 `boxes = np.array([[10, 20, 110, 220], [300, 100, 400, 300]], dtype=np.float32)`(`x1, y1, x2, y2` 픽셀 좌표)를 이미지 크기 `W=640, H=480`으로 나눠 0~1 범위로 정규화한다. 반복문 없이 `np.array([W, H, W, H])` 하나로 나눠지는지 확인한다. 이어서 `(N, 4)`와 `(M, 4)` 박스 배열에서 모든 쌍의 교차 너비 `min(x2) - max(x1)`을 `(N, M)` 배열로 구하는 식을 `[:, None]`과 `[None, :]`로 써 본다. Day 23의 IoU 구현 준비다.

## 3. 확인 문제

**문제 1.** `float32` 배열의 shape이 `(100, 200, 3)`이고 C 순서로 연속일 때 strides는 얼마인가? 이 배열을 `transpose(2, 0, 1)`하면 shape과 strides는?

<details><summary>답</summary>
원래 strides는 `(2400, 12, 4)`다. 마지막 축은 요소 1개(4바이트), 가운데 축은 3개x4 = 12바이트, 첫 축은 200x3x4 = 2,400바이트다. `transpose(2, 0, 1)`은 shape을 `(3, 100, 200)`으로, strides를 `(4, 2400, 12)`로 맞바꿀 뿐 데이터를 옮기지 않는다. 따라서 C 연속이 아니고, 모델 입력으로 넘기기 전에는 `np.ascontiguousarray`로 복사하는 것이 안전하다.
</details>

**문제 2.** `a = np.arange(6).reshape(2, 3)`일 때 `a.T.reshape(6)`을 수정하면 `a`가 바뀌는가? 이유는?

<details><summary>답</summary>
바뀌지 않는다. `a.T`는 strides가 `(4, 12)` 계열(요소 단위로는 `(1, 3)`)이라, 논리적 읽기 순서(0, 3, 1, 4, 2, 5)가 메모리 순서와 다르다. 이 순서를 하나의 stride로 표현할 수 없으므로 `reshape`는 복사본을 만든다. `a.reshape(6)`이나 `a.T.ravel(order='K')`처럼 메모리 순서와 일치하는 경우에만 view가 된다. 공유 여부는 `np.shares_memory`로 확인할 수 있다.
</details>

**문제 3.** shape이 `(8, 1, 6, 1)`인 배열과 `(7, 1, 5)`인 배열을 더하면 결과 shape은? `(3,)`과 `(4,)`를 더하면 어떻게 되는가?

<details><summary>답</summary>
오른쪽 끝에 맞춰 `(8, 1, 6, 1)`과 `(1, 7, 1, 5)`로 보고 축마다 큰 값을 취해 `(8, 7, 6, 5)`가 된다. `(3,)`과 `(4,)`는 마지막 축에서 3과 4가 같지도 않고 1도 아니므로 `ValueError`가 난다.
</details>

## 4. 더 보기

- NumPy 배열 객체 내부 구조(메모리 레이아웃, strides): https://numpy.org/doc/stable/reference/arrays.ndarray.html
- NumPy 브로드캐스팅 공식 설명: https://numpy.org/doc/stable/user/basics.broadcasting.html
- NumPy 복사와 view: https://numpy.org/doc/stable/user/basics.copies.html

## 5. 다음 시간

Day 4. numpy 2: 인덱싱과 벡터화, 이미지는 배열. 반복문 없이 이미지를 연산하고 HWC·`uint8` 표현을 다룬다.
