/* Giao diện demo ViFood-54: chuyển trang, đưa ảnh vào (chọn / kéo thả / Ctrl+V / máy ảnh), đặt nhãn hộp, nối dòng với hộp.
   Các nút trong HTML mang data-act; việc nặng do Python làm qua nút ẩn trong #bridge (up1..3 ảnh, pick/run/find/again nút). */
(() => {
  const root = document.documentElement, $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const VF = window.VF = { v: '' };
  root.dataset.tab = '1'; root.dataset.cap = 'vi';  /* cap: caption đang hiện bằng tiếng Việt hay tiếng Anh, giữ nguyên khi đổi ảnh */

  const tab = () => root.dataset.tab;
  const press = (id) => { const b = $(`#bridge #${id}`); (b && b.tagName !== 'BUTTON' && $('button', b) || b)?.click(); };
  const send = (id, v) => { VF.v = String(v); press(id); };
  const busy = (on) => root.classList.toggle('busy', on);
  const go = (n) => { root.dataset.tab = n; root.classList.remove('opt'); requestAnimationFrame(tidy); };

  /* ── ảnh vào ── */
  async function put(file) {
    const t = tab();
    if (!file || t === '4') return;
    if (!/^image\//.test(file.type || 'image/')) return;
    busy(true);
    let inp = null;
    for (let i = 0; i < 60 && !inp; i++) { inp = $(`#up${t} input[type=file]`); if (!inp) await new Promise(r => setTimeout(r, 50)); }
    if (!inp) { busy(false); return; }
    const dt = new DataTransfer();
    dt.items.add(new File([file], file.name || 'anh.png', { type: file.type || 'image/png' }));
    inp.files = dt.files;
    inp.dispatchEvent(new Event('change', { bubbles: true }));
  }
  function choose(capture) {
    const i = Object.assign(document.createElement('input'), { type: 'file', accept: 'image/*' });
    if (capture) i.capture = 'environment';
    i.onchange = () => put(i.files[0]);
    i.click();
  }
  async function camera() {
    if (!navigator.mediaDevices?.getUserMedia) return choose(true);  /* trang http: điện thoại vẫn mở được máy ảnh theo cách này */
    let st;
    try { st = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment', width: { ideal: 1600 } } }); } catch { return choose(true); }
    const d = document.createElement('div'); d.id = 'cam'; d.className = 'vf';
    d.innerHTML = '<div><video autoplay playsinline muted></video><button class="btn">Chụp</button></div><button class="ib x" aria-label="Đóng">✕</button>';
    const v = $('video', d), end = () => { st.getTracks().forEach(t => t.stop()); d.remove(); };
    v.srcObject = st; document.body.append(d);
    $('.x', d).onclick = end;
    $('.btn', d).onclick = () => {
      const c = Object.assign(document.createElement('canvas'), { width: v.videoWidth, height: v.videoHeight });
      c.getContext('2d').drawImage(v, 0, 0);
      c.toBlob(b => { end(); put(new File([b], 'chup.jpg', { type: 'image/jpeg' })); }, 'image/jpeg', .95);
    };
  }

  /* khung caption cao vừa đủ để thấy hết câu (tối đa theo max-height trong style.css) */
  function fit(focus) {
    const t = $('.pan.ed .cap [data-l=' + root.dataset.cap + ']'); if (!t) return;
    t.style.height = 'auto'; t.style.height = t.scrollHeight + t.offsetHeight - t.clientHeight + 'px';
    if (focus) t.focus({ preventScroll: true });
  }

  /* ── nút ── */
  const find = () => { const q = $('#p2 .q'); busy(true); send('find2', q ? q.innerText.replace(/\s+/g, ' ').trim() : ''); };
  document.addEventListener('click', (e) => {
    const g = e.target.closest('[data-go]'); if (g) return go(g.dataset.go);
    const a = e.target.closest('[data-act]');
    if (a) {
      const k = a.dataset.act;
      if (k === 'choose') choose(false);
      else if (k === 'cam') camera();
      else if (k === 'opts') root.classList.toggle('opt');
      else if (k === 'pick') { busy(true); send('pick' + tab(), a.dataset.i); }
      else if (k === 'again') press('again' + tab());
      else if (k === 'find') find();
      else if (k === 'edit') { const p = a.closest('.pan'); p.classList.add('ed'); fit(true); }
      else if (k === 'lang') { root.dataset.cap = root.dataset.cap === 'vi' ? 'en' : 'vi'; fit(true); }
      else if (k === 'close') a.closest('.pan').classList.remove('ed');
      else if (k === 'undo') { const c = a.closest('.cap'); $$('textarea', c).forEach(t => { t.value = t.defaultValue; }); delete c.dataset.l; fit(); }
      else if (k === 'recap') { const c = a.closest('.cap'), l = c.dataset.l || 'en'; busy(true); send('recap1', l + ':' + $(`[data-l=${l}]`, c).value); }
      else if (k === 'dish') dish(+a.dataset.i);
      return;
    }
    if (root.classList.contains('opt') && !e.target.closest('#opts, .options, [role=listbox]')) root.classList.remove('opt');
  });
  document.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') { root.classList.remove('opt'); $$('.pan.ed').forEach(p => p.classList.remove('ed')); }
    if (e.key === 'Enter' && e.target.closest?.('.q')) { e.preventDefault(); find(); }
  });
  document.addEventListener('paste', (e) => {
    const it = [...(e.clipboardData?.items || [])].find(i => i.type?.startsWith('image/'));
    if (it) { e.preventDefault(); return put(it.getAsFile()); }
    if (e.target.closest?.('.q')) { e.preventDefault(); document.execCommand('insertText', false, e.clipboardData.getData('text/plain')); }
  });
  for (const ev of ['dragover', 'dragleave', 'drop']) document.addEventListener(ev, (e) => {
    if (![...(e.dataTransfer?.types || [])].includes('Files')) return;
    e.preventDefault();
    $$('.drop').forEach(d => d.classList.toggle('over', ev === 'dragover'));
    if (ev === 'drop') put(e.dataTransfer.files[0]);
  });

  /* ── rê chuột: dòng <-> hộp ── */
  let last = null;
  document.addEventListener('mouseover', (e) => {
    const s = e.target.closest?.('[data-d]'), sc = s?.closest('.sc, .pan');
    if (s === last) return; last = s;
    $$('.hl').forEach(x => x.classList.remove('hl')); $$('.on[data-d]').forEach(x => x.classList.remove('on', 'me'));
    if (!s) return;
    sc.classList.add('hl');
    $$(`[data-d="${s.dataset.d}"]`, sc).forEach(x => { x.classList.add('on'); if (s.dataset.b && x.dataset.b === s.dataset.b) x.classList.add('me'); });
    if (s.dataset.b) place(s.closest('.pic'));
  });

  /* ── nhãn không đè nhau: thử lần lượt vài vị trí quanh hộp, lấy chỗ trống đầu tiên ── */
  function place(pic) {
    if (!pic || !pic.clientWidth) return;
    const W = pic.clientWidth, H = pic.clientHeight, done = [], g = 5;
    for (const t of $$('.tg', pic)) {
      const b = $(`.bx[data-b="${t.dataset.b}"]`, pic); if (!b || getComputedStyle(t).display === 'none') continue;
      const w = t.offsetWidth, h = t.offsetHeight, x = b.offsetLeft, y = b.offsetTop, bw = b.offsetWidth, bh = b.offsetHeight;
      const c = [[x + g + 2, y + g + 2], [x, y - h - g], [x + bw - w, y - h - g], [x + g + 2, y + bh - h - g - 2], [x + bw - w - g, y + g + 2], [x, y + bh + g], [x + bw - w, y + bh + g]];
      if (w > bw - 12 || h > bh * .45) c.splice(0, 1);  /* hộp nhỏ: không đặt nhãn đè lên món */
      let best = null, cost = 1e9;
      for (let [px, py] of c) {
        px = Math.max(3, Math.min(px, W - w - 3)); py = Math.max(3, Math.min(py, H - h - 3));
        const o = done.reduce((s, r) => s + Math.max(0, Math.min(px + w, r[2]) - Math.max(px, r[0]) + 4) * Math.max(0, Math.min(py + h, r[3]) - Math.max(py, r[1]) + 4), 0);
        if (o < cost) { cost = o; best = [px, py]; } if (!o) break;
      }
      t.style.left = best[0] + 'px'; t.style.top = best[1] + 'px'; t.classList.add('ok'); done.push([best[0], best[1], best[0] + w, best[1] + h]);
    }
  }

  /* ── 54 món (chạy hoàn toàn ở trình duyệt) ── */
  const plain = (s) => s.toLowerCase().normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd');
  const num = (x) => String(x).replace('.', ',');
  function dish(i) {
    const d = window.VF_DISHES?.[i], el = $('#p4 .det'); if (!d || !el) return;
    $$('#p4 .grid .on').forEach(x => x.classList.remove('on')); $(`#p4 .grid [data-i="${i}"]`)?.classList.add('on');
    const im = $('.plate img', el); im.hidden = !d.t; if (d.t) im.src = d.t; im.title = d.v;
    const h = $('h2', el); h.textContent = d.n; h.title = d.en;
    $('.n span', el).textContent = d.k; $('.n', el).title = d.s;
    $$('.m b span', el).forEach((b, j) => { b.textContent = num(d.m[j]); });
    $('.al span', el).textContent = d.a.join(' · '); $('.al', el).style.visibility = d.a.length ? '' : 'hidden';
  }
  document.addEventListener('input', (e) => {
    if (e.target.matches('.cap textarea')) { e.target.closest('.cap').dataset.l = e.target.dataset.l; fit(); return; }  /* bản sửa sau cùng là bản được dùng */
    if (e.target.id !== 'dq') return;
    const q = plain(e.target.value.trim()); let first = -1;
    $$('#p4 .grid .cir').forEach(c => { const ok = !q || plain(window.VF_DISHES[+c.dataset.i].h).includes(q); c.style.display = ok ? '' : 'none'; if (ok && first < 0) first = +c.dataset.i; });
    if (q && first >= 0) dish(first);
  });

  /* ── theo dõi Gradio vẽ lại ── */
  function tidy() {
    $$('.pic').forEach(place); fit();
    const b = $('#p2 .band'); if (b?.offsetHeight) root.style.setProperty('--bh', b.offsetHeight + 'px');
  }
  let raf = 0;
  const seen = new MutationObserver((ms) => {
    if (document.body.classList.contains('dark')) document.body.classList.remove('dark');  /* giao diện chỉ có bản sáng */
    if (ms.some(m => [...m.addedNodes].some(n => n.nodeType === 1 && (n.matches?.('.sc, .toast-body, .toast-wrap *') || n.querySelector?.('.sc, .toast-body'))))) busy(false);
    const ph = $('#phase')?.textContent.trim(); if (ph) $$('.load .w').forEach(w => { if (w.textContent !== ph) w.textContent = ph; });
    if (!raf) raf = requestAnimationFrame(() => { raf = 0; tidy(); });
  });
  const boot = () => seen.observe(document.body, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: ['class'] });
  document.body ? boot() : document.addEventListener('DOMContentLoaded', boot);
  addEventListener('resize', () => requestAnimationFrame(tidy));
  document.fonts?.ready.then(tidy);
})();
