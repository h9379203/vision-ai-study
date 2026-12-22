"""CURRICULUM.md와 lessons/dayNN.html로 목록 페이지(index.html)를 만든다.

사용: python3 tools/build_index.py   (저장소 루트에서)
"""
import html
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WEEKS = {
    1: "Python·numpy·OpenCV", 2: "PyTorch 기초", 3: "전이학습과 평가", 4: "객체 탐지 1",
    5: "객체 탐지 2", 6: "안면인식", 7: "위조얼굴탐지", 8: "Edge 추론 1: ONNX",
    9: "Edge 추론 2: 최적화", 10: "VLM·SLM과 정리",
}


def rows():
    for line in (ROOT / "CURRICULUM.md").read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$", line)
        if m:
            yield int(m[1]), int(m[2]), m[3], m[4]


def main():
    items = list(rows())
    done = {d for d, *_ in items if (ROOT / "lessons" / f"day{d:02d}.html").exists()}
    latest = max(done) if done else 0
    weeks = []
    for w in sorted({w for _, w, *_ in items}):
        lis = []
        for d, ww, topic, goal in items:
            if ww != w:
                continue
            cls = "done" + (" today" if d == latest else "") if d in done else ""
            t = html.escape(topic)
            title = f'<a class="t" href="lessons/day{d:02d}.html">{t}</a>' if d in done else f'<span class="t">{t}</span>'
            lis.append(f'<li class="{cls}" title="{html.escape(goal)}"><span class="d">Day {d}</span>{title}</li>')
        weeks.append(f'<div class="week"><h2>{w}주 · {html.escape(WEEKS.get(w, ""))}</h2><ul class="days">{"".join(lis)}</ul></div>')
    page = f"""<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Vision AI 70일</title>
<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Instrument+Sans:wght@400;600&family=Noto+Sans+KR:wght@400;700;900&family=Sofia+Sans+Condensed:wght@800;900&display=swap" rel="stylesheet">
<link rel="stylesheet" href="assets/lesson.css">
</head>
<body>
<header class="wrap">
  <p class="kicker">하루 한 단원 · {len(done)}/{len(items)}일 진행</p>
  <h1>정보보안용 Vision AI 엔진을 70일 동안 직접 만들어 본다</h1>
  <p class="lead">C/C++ 개발자가 Python·PyTorch부터 객체 탐지, 안면인식, 위조얼굴탐지, Edge 추론(ONNX·C++), VLM·SLM까지 익히는 과정이다. 교안마다 그림을 눌러 보며 개념을 잡고, 실습 코드를 돌린 뒤 확인 문제로 점검한다.</p>
</header>
<main class="wrap weeks">
{chr(10).join(weeks)}
</main>
<footer class="wrap">실습 환경: MacBook Pro M4 · PyTorch MPS. 커리큘럼 원본은 <a href="https://github.com/h9379203/vision-ai-study/blob/main/CURRICULUM.md">CURRICULUM.md</a>.</footer>
</body>
</html>
"""
    (ROOT / "index.html").write_text(page, encoding="utf-8")
    print(f"index.html: {len(done)} lessons")


if __name__ == "__main__":
    main()
