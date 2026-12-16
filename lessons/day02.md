# Day 2. C++ 개발자를 위한 Python 중급 문법

- 목표:
  - 타입 힌트와 `dataclass`로 C++의 `struct`·`std::optional`·템플릿에 해당하는 것을 Python으로 쓴다.
  - 컨텍스트 매니저(`with`)를 RAII와 비교하고, 제너레이터로 프레임을 한 장씩 흘려보내는 파이프라인을 만든다.
  - 예외 처리(`try/except/else/finally`, `raise ... from`)를 에러 코드 방식과 비교해 쓴다.
- 예상 시간: 70분
- 준비물: 없음(Day 1의 `.venv`, numpy 사용). 선택 사항으로 타입 검사기 `mypy`를 설치한다(`uv pip install mypy`, 수십 MB 이하, MIT 라이선스). 내려받는 데이터나 모델은 없다.

## 1. 개념

Python 문법 전체를 훑지 않는다. 이 과정의 코드(박스, 탐지 결과, 타이머, 프레임 루프, 파서)에 실제로 쓰는 다섯 가지만 C++과 대응시켜 정리한다.

### 1.1 변수는 객체를 가리키는 이름이다

C++의 변수는 메모리 칸이고, Python의 변수는 객체를 가리키는 참조(이름표)다. 모든 값이 힙의 객체이고 변수는 포인터처럼 동작한다고 보면 된다.

- `b = a`는 객체를 복사하지 않고 같은 객체에 이름표를 하나 더 붙인다. `struct` 값 복사와 다르다.
- 함수 인자도 같은 방식이라, 리스트를 넘겨 함수 안에서 `append`하면 호출한 쪽에도 보인다. "항상 `shared_ptr`로 넘기는 언어"로 기억하면 된다.
- 함수 기본값은 함수를 정의할 때 한 번만 평가된다. `def f(x=[])`의 `[]`는 `static` 변수처럼 호출 사이에 공유된다. 이 함정 때문에 기본값에는 `None`이나 `field(default_factory=...)`를 쓴다.

### 1.2 타입 힌트

```python
def best(dets: list[Detection], min_score: float = 0.5) -> Detection | None: ...
```

| Python | C++ |
|---|---|
| `list[int]` | `std::vector<int>` |
| `dict[str, int]` | `std::unordered_map<std::string, int>` |
| `tuple[int, int]` | `std::pair<int,int>` / `std::tuple` |
| `X \| None` | `std::optional<X>` |
| `Callable[[int], str]` | `std::function<std::string(int)>` |
| `def f[T](x: T) -> T` | `template <typename T> T f(T x)` (Python 3.12 문법) |

C++과 결정적으로 다른 점은 **힌트를 실행 시에 검사하지 않는다**는 것이다. 컴파일러가 없으므로 `add(x: int, y: int)`에 문자열을 넘겨도 그냥 돈다. 힌트는 읽는 사람과 외부 도구(`mypy`, 에디터)를 위한 선언이다. 헤더의 선언을 별도 정적 분석기로 검사하는 구조로 보면 된다. 그래도 쓰는 이유는 70일 동안 코드가 쌓이면 "이 함수가 무엇을 받아 무엇을 돌려주는가"가 가장 먼저 사라지는 정보이기 때문이다.

### 1.3 dataclass

`@dataclass`는 필드 선언만 보고 생성자, `==`, `repr`(`operator<<`에 해당)을 만들어 주는 데코레이터다. 데이터만 담는 `struct`를 쓰는 자리에 쓴다.

- `frozen=True`: 필드 수정 시 예외가 난다. `const` 객체에 가깝다. 값을 바꾸려면 `dataclasses.replace(obj, x1=3)`로 새 객체를 만든다.
- `slots=True`: 인스턴스별 `__dict__`를 없애 메모리를 줄이고, 속성이 고정된 객체가 된다. 클래스 레이아웃이 고정되는 것과 비슷하다.
- `field(default_factory=list)`: 인스턴스마다 새 리스트를 만든다. `tags: list[str] = []`처럼 쓰면 dataclass가 `ValueError`로 막아 준다.
- `__post_init__`: 생성 직후 호출된다. 불변식 검사(예: `x2 >= x1`)를 넣는 자리다.

### 1.4 컨텍스트 매니저는 RAII의 대응물이다

C++에서는 객체가 스코프를 벗어나면 소멸자가 확정적으로 돈다. Python 객체는 참조 카운트가 0이 될 때(CPython) 또는 GC가 돌 때 정리되므로, 파일·소켓·카메라처럼 "반드시 이 지점에서 닫아야 하는" 자원은 `with`로 쓴다.

- `__enter__`가 생성자 이후, `__exit__`가 소멸자 역할이다. `with` 블록에서 예외가 나도 `__exit__`는 호출된다.
- `with A, B:`에서 정리는 B, A 순서로, 즉 생성의 역순이다. 소멸자 순서와 같다.
- `__exit__`가 `True`를 반환하면 예외를 삼킨다. 보통은 `False`(또는 `None`)를 돌려 예외를 그대로 전파한다.
- `@contextmanager`를 쓰면 클래스 대신 제너레이터 함수로 만들 수 있다. `yield` 앞이 enter, `try/finally`의 `finally`가 exit이다.

### 1.5 제너레이터

`yield`가 들어간 함수는 호출해도 본문이 실행되지 않고 제너레이터 객체를 돌려준다. `next()`가 불릴 때마다 다음 `yield`까지 실행하고, 스택 프레임을 힙에 보관한 채 멈춘다. 입력 이터레이터와 코루틴의 중간쯤으로 이해하면 된다.

이 과정에서 중요한 이유는 메모리다. 640x480 BGR `uint8` 프레임 한 장은 640x480x3 = 921,600바이트(약 0.9MB)다. 1,000장을 리스트에 담으면 약 0.9GB지만, 제너레이터는 한 번에 한 장만 존재한다. 카메라 → 전처리 → 추론 → 후처리를 제너레이터로 이어 붙이면 유닉스 파이프처럼 느슨하게 결합된다. Day 6의 캡처 루프에서 이 구조를 그대로 쓴다.

### 1.6 예외

C++에서 에러 코드와 예외를 섞어 쓰던 습관과 달리, Python에서는 예외가 표준 오류 경로다. `for` 루프의 종료도 내부적으로 `StopIteration` 예외다.

- `try / except / else / finally`: `else`는 try가 예외 없이 끝났을 때만, `finally`는 항상 실행된다.
- 구체적인 예외 타입만 잡는다. `except:`나 `except Exception:`으로 뭉뚱그려 잡으면 버그가 숨는다.
- `raise NewError(...) from e`는 원인을 `__cause__`에 연결한다. `std::throw_with_nested`와 비슷하며, 저수준 오류(`ValueError`)를 도메인 오류(`DetectionParseError`)로 감싸 올릴 때 쓴다.
- `noexcept`나 예외 명세는 없다. 대신 `with`로 자원을 보호한다.
- 사용자 정의 예외는 `Exception`(또는 `ValueError`, `RuntimeError` 같은 적절한 하위 클래스)을 상속한다.

## 2. 실습

### 단계 1. 디렉터리 준비

```bash
cd ~/vision-ai-study
source .venv/bin/activate
mkdir -p labs/day02
```

### 단계 2. 예제 코드

`labs/day02/py_midlevel.py`를 만든다. 이후 단원에서 쓸 `Box`, `Detection`, `Timer`, 프레임 제너레이터의 원형이다.

```python
"""Day 2: C++ 개발자를 위한 Python 중급 문법.

타입 힌트, dataclass, 컨텍스트 매니저, 제너레이터, 예외를 한 파일에서 확인한다.
"""
import time
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
from types import TracebackType

import numpy as np


# ------------------------------------------------ 1. 타입 힌트 + dataclass
@dataclass(frozen=True, slots=True)
class Box:
    """(x1, y1, x2, y2) 좌상단-우하단 박스. frozen이면 const 객체처럼 수정할 수 없다."""
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError(f"invalid box: {self}")

    @property
    def area(self) -> float:
        return (self.x2 - self.x1) * (self.y2 - self.y1)

    def iou(self, other: "Box") -> float:
        iw = min(self.x2, other.x2) - max(self.x1, other.x1)
        ih = min(self.y2, other.y2) - max(self.y1, other.y1)
        inter = max(iw, 0.0) * max(ih, 0.0)
        union = self.area + other.area - inter
        return inter / union if union > 0 else 0.0


@dataclass
class Detection:
    box: Box
    score: float
    label: str = "object"
    tags: list[str] = field(default_factory=list)   # 기본값에 [] 를 직접 쓰면 오류


def best(dets: list[Detection], min_score: float = 0.5) -> Detection | None:
    """조건을 만족하는 탐지 중 점수가 가장 높은 것. 없으면 None."""
    ok = [d for d in dets if d.score >= min_score]
    return max(ok, key=lambda d: d.score) if ok else None


def demo_dataclass() -> None:
    print("\n== dataclass ==")
    a = Box(0, 0, 10, 10)
    b = Box(5, 5, 15, 15)
    print(a)                                          # __repr__ 자동 생성
    print("a == Box(0,0,10,10):", a == Box(0, 0, 10, 10))   # __eq__ 자동 생성
    print(f"iou = {a.iou(b):.4f}")                    # 25 / 175
    try:
        a.x1 = 3                                      # frozen이라 예외
    except Exception as e:
        print("수정 시도:", type(e).__name__)
    d1, d2 = Detection(a, 0.9), Detection(b, 0.3)
    d1.tags.append("person")
    print("d2.tags:", d2.tags)                        # 인스턴스마다 별개 리스트
    print("best:", best([d1, d2]))
    print("best(0.95):", best([d1, d2], min_score=0.95))

    def add(x: int, y: int) -> int:
        return x + y
    print("add('a','b'):", add("a", "b"))             # 힌트는 실행 시 검사하지 않는다


# ------------------------------------------------ 2. 컨텍스트 매니저
class Timer:
    """with 블록의 경과 시간(ms)을 잰다. __enter__/__exit__ 방식."""

    def __init__(self, name: str) -> None:
        self.name = name
        self.elapsed_ms = 0.0
        self._t0 = 0.0

    def __enter__(self) -> "Timer":
        self._t0 = time.perf_counter()
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> bool:
        self.elapsed_ms = (time.perf_counter() - self._t0) * 1000
        status = "예외 발생" if exc_type else "정상"
        print(f"[{self.name}] {self.elapsed_ms:.2f} ms ({status})")
        return False                                  # True면 예외를 삼킨다


@contextmanager
def opened(name: str) -> Iterator[str]:
    """제너레이터로 쓰는 컨텍스트 매니저. yield 앞이 enter, finally가 exit."""
    print(f"[{name}] open")
    try:
        yield name
    finally:
        print(f"[{name}] close")


def demo_context() -> None:
    print("\n== context manager ==")
    with Timer("sum") as t:
        s = sum(range(1_000_000))
    print("elapsed_ms 속성:", round(t.elapsed_ms, 2), "sum:", s)

    try:
        with opened("device"), Timer("fail"):         # 정리는 생성의 역순
            raise RuntimeError("처리 중 오류")
    except RuntimeError as e:
        print("밖에서 받음:", e)


# ------------------------------------------------ 3. 제너레이터
def camera(n_frames: int) -> Iterator[np.ndarray]:
    """가짜 카메라. 프레임을 한 장씩 만들어 넘긴다(리스트로 만들지 않는다)."""
    print("[camera] open")
    try:
        for i in range(n_frames):
            yield np.full((480, 640, 3), i, dtype=np.uint8)
    finally:
        print("[camera] release")


def every_nth[T](items: Iterable[T], n: int) -> Iterator[T]:
    """n번째마다 하나씩 통과시킨다. Python 3.12의 제네릭 문법([T])."""
    for i, item in enumerate(items):
        if i % n == 0:
            yield item


def batched[T](items: Iterable[T], size: int) -> Iterator[list[T]]:
    """size개씩 묶는다. (표준 itertools.batched는 튜플을 돌려준다)"""
    buf: list[T] = []
    for item in items:
        buf.append(item)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def demo_generator() -> None:
    print("\n== generator ==")
    gen = camera(10)
    print("만들었을 뿐, 아직 실행 전:", type(gen).__name__)
    pipeline = batched(every_nth(gen, 2), 2)          # 프레임 0,2,4,6,8 -> 2장씩
    for batch in pipeline:
        print("batch:", [int(f[0, 0, 0]) for f in batch], "shape:", batch[0].shape)

    print("-- 중간에 break")
    with closing(camera(100)) as cam:                 # close()를 보장
        for i, _frame in enumerate(cam):
            if i == 2:
                break


# ------------------------------------------------ 4. 예외
class DetectionParseError(Exception):
    """탐지 결과 문자열 해석 실패."""


def parse_box(text: str) -> Box:
    try:
        x1, y1, x2, y2 = (float(v) for v in text.split(","))
        return Box(x1, y1, x2, y2)
    except ValueError as e:     # 숫자 변환 실패, 개수 불일치, 박스 검증 실패
        raise DetectionParseError(f"bad box text: {text!r}") from e


def demo_exception() -> None:
    print("\n== exception ==")
    tried = 0
    for text in ["10,20,30,40", "10,20,abc,40", "10,20,30", "30,20,10,40"]:
        try:
            box = parse_box(text)
        except DetectionParseError as e:
            print(f"{text!r:16} -> 실패: {e} (원인: {type(e.__cause__).__name__})")
        else:                                         # try가 성공했을 때만
            print(f"{text!r:16} -> {box}")
        finally:
            tried += 1                                # 성공/실패와 무관하게 실행
    print("시도 횟수:", tried)


if __name__ == "__main__":
    demo_dataclass()
    demo_context()
    demo_generator()
    demo_exception()
```

### 단계 3. 실행

```bash
python labs/day02/py_midlevel.py
```

예상 출력(시간 값은 환경마다 다르다):

```
== dataclass ==
Box(x1=0, y1=0, x2=10, y2=10)
a == Box(0,0,10,10): True
iou = 0.1429
수정 시도: FrozenInstanceError
d2.tags: []
best: Detection(box=Box(x1=0, y1=0, x2=10, y2=10), score=0.9, label='object', tags=['person'])
best(0.95): None
add('a','b'): ab

== context manager ==
[sum] 12.34 ms (정상)
elapsed_ms 속성: 12.34 sum: 499999500000
[device] open
[fail] 0.01 ms (예외 발생)
[device] close
밖에서 받음: 처리 중 오류

== generator ==
만들었을 뿐, 아직 실행 전: generator
[camera] open
batch: [0, 2] shape: (480, 640, 3)
batch: [4, 6] shape: (480, 640, 3)
[camera] release
batch: [8] shape: (480, 640, 3)
-- 중간에 break
[camera] open
[camera] release

== exception ==
'10,20,30,40'    -> Box(x1=10.0, y1=20.0, x2=30.0, y2=40.0)
'10,20,abc,40'   -> 실패: bad box text: '10,20,abc,40' (원인: ValueError)
'10,20,30'       -> 실패: bad box text: '10,20,30' (원인: ValueError)
'30,20,10,40'    -> 실패: bad box text: '30,20,10,40' (원인: ValueError)
시도 횟수: 4
```

확인할 지점은 네 가지다.

- `add('a','b')`가 오류 없이 `ab`를 돌려준다. 힌트는 실행에 영향이 없다.
- `[device] open` → `[fail]` → `[device] close` 순서다. 예외가 나도 `__exit__`와 `finally`가 생성의 역순으로 돈다.
- `[camera] release`가 마지막 배치(`[8]`)보다 먼저 찍힌다. 입력이 고갈되어 `finally`가 실행된 뒤에 `batched`가 남은 한 묶음을 내보내기 때문이다.
- `camera(10)`을 만든 직후에는 `[camera] open`이 찍히지 않는다. 본문은 첫 `next()`에서 시작한다.

### 단계 4. (선택) 타입 검사기로 확인

```bash
uv pip install mypy
mypy labs/day02/py_midlevel.py
```

`a.x1 = 3`(frozen 필드 수정)과 `add("a", "b")`(인자 타입 불일치)가 오류로 보고된다. 실행 시에는 통과하던 코드를 정적으로 잡는 것이다. 이 두 줄은 의도한 오류이므로 지우지 않는다.

### 단계 5. 직접 바꿔 보기

1. `Box`에 `from_xywh(cls, x, y, w, h)` 클래스 메서드(`@classmethod`)를 추가하고, `w`나 `h`가 음수이면 `ValueError`가 나게 한다. `parse_box`가 `"x,y,w,h"` 형식도 받도록 확장하고, 실패 시 `DetectionParseError`로 감싸 올리는지 확인한다.
2. `fps_counter(frames: Iterable[T], every: int = 10) -> Iterator[T]` 제너레이터를 만든다. 프레임을 그대로 통과시키면서 `time.perf_counter()`로 `every`장마다 평균 FPS를 출력한다. `camera(100)`에 연결해 동작을 본다. Day 6의 FPS 측정에 그대로 쓴다.

## 3. 확인 문제

**문제 1.** `tags: list[str] = []`처럼 dataclass 필드에 리스트를 기본값으로 직접 쓰면 어떻게 되는가? 이 제약이 필요한 이유는?

<details><summary>답</summary>
dataclass가 클래스를 만드는 시점에 `ValueError`(mutable default ... use default_factory)를 낸다. 기본값은 정의 시 한 번만 평가되어 모든 인스턴스가 같은 리스트를 공유하게 되므로, 한 객체의 `append`가 다른 객체에 보이는 버그가 생긴다. C++의 클래스 `static` 멤버를 인스턴스 멤버로 착각한 것과 같은 상황이다. `field(default_factory=list)`는 인스턴스를 만들 때마다 새 리스트를 만든다.
</details>

**문제 2.** C++ 소멸자 대신 `with`를 쓰는 이유는? 그리고 `__exit__`가 `True`를 돌려주면 어떻게 되는가?

<details><summary>답</summary>
Python 객체는 스코프를 벗어나는 시점이 아니라 참조 카운트가 0이 되거나 GC가 돌 때 정리된다. 다른 곳에 참조가 남아 있으면 정리가 미뤄지므로, 닫는 시점이 중요한 자원(파일, 소켓, 카메라)은 `with`로 확정한다. `__exit__`가 `True`를 반환하면 블록 안에서 발생한 예외가 삼켜져 밖으로 전파되지 않는다. 그래서 보통은 `False`를 돌려 예외를 그대로 올린다.
</details>

**문제 3.** 640x480 BGR `uint8` 프레임 1,000장을 `list`에 담는 방식과 제너레이터로 한 장씩 처리하는 방식의 메모리 차이를 어림해 보라.

<details><summary>답</summary>
한 장은 640x480x3 = 921,600바이트다. 1,000장을 리스트에 담으면 약 921.6MB로, 24GB 메모리라도 장시간 캡처에는 부담이 되고 프레임 수에 비례해 커진다. 제너레이터는 한 번에 한 장(약 0.9MB)과 소량의 상태만 가지므로 프레임 수와 무관하게 메모리가 일정하다. 대신 한 번 소비하면 다시 처음부터 읽을 수 없고, 필요하면 `list()`로 한꺼번에 모으거나 소스를 다시 만들어야 한다.
</details>

## 4. 더 보기

- dataclasses 공식 문서: https://docs.python.org/3/library/dataclasses.html
- contextlib 공식 문서: https://docs.python.org/3/library/contextlib.html
- Python 튜토리얼, 오류와 예외: https://docs.python.org/3/tutorial/errors.html

## 5. 다음 시간

Day 3. numpy 1: ndarray와 브로드캐스팅. dtype·shape·stride를 C++ 메모리 레이아웃과 연결해 이해한다.
