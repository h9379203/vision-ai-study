// Vision AI 70일 교안 공통 동작: 코드 복사 버튼, 이전/다음 교안 링크.
(() => {
  // 코드 블록마다 복사 버튼
  document.querySelectorAll('.code').forEach(box => {
    const pre = box.querySelector('pre');
    if (!pre || box.querySelector('.copy')) return;
    const b = document.createElement('button');
    b.className = 'copy'; b.type = 'button'; b.textContent = '복사';
    b.addEventListener('click', async () => {
      try { await navigator.clipboard.writeText(pre.innerText); b.textContent = '복사됨'; }
      catch { b.textContent = '복사 실패'; }
      setTimeout(() => (b.textContent = '복사'), 1500);
    });
    box.appendChild(b);
  });

  // 파일 이름(dayNN.html)으로 이전·다음 교안 링크를 만든다. 다음 교안은 있을 때만 보인다.
  const m = location.pathname.match(/day(\d{2})\.html$/);
  if (!m) return;
  const n = parseInt(m[1], 10);
  const name = k => `day${String(k).padStart(2, '0')}.html`;
  document.querySelectorAll('[data-nav=prev]').forEach(a => {
    if (n > 1) { a.href = name(n - 1); a.hidden = false; } else a.hidden = true;
  });
  const nexts = document.querySelectorAll('[data-nav=next]');
  nexts.forEach(a => (a.hidden = true));
  if (n < 70) fetch(name(n + 1), { method: 'HEAD' }).then(r => {
    if (r.ok) nexts.forEach(a => { a.href = name(n + 1); a.hidden = false; });
  }).catch(() => {});
})();
