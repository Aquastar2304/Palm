/* Project Palm — interactive pipeline demo.
 *
 * Honesty rules this file follows:
 *  - Every number, image and probability comes from /api/process, which runs
 *    the project's real code and saved model.  Nothing here is random or fixed.
 *  - A stage animates only after the server has streamed that stage's real
 *    result (stepState() === 'ready').  Until then the stage shows "waiting".
 *  - The neural-network drawing in the Classification stage is labelled as an
 *    illustration: the model is frozen and already trained; nothing trains here.
 */
"use strict";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const CANCEL = Symbol("cancel");
const CLASSES = ["Tantra", "astrology", "literature"];
const CCOL = { Tantra: "#5A1A12", astrology: "#D9A24E", literature: "#DDBDB6" };
const ORDER = ["detection", "cropping", "tiling", "preprocess", "classify", "page"];
const NEED = { detection: "detection", cropping: "crop", tiling: "tiling",
               preprocess: "preprocess", classify: "classify", page: "classify" };
const ERR_AT = { upload: "detection", detection: "detection", cropping: "cropping",
                 tiling: "tiling", classification: "classify" };
const PILL = { upload: 0, detection: 1, cropping: 2, tiling: 3, preprocess: 4,
               classify: 5, page: 6, results: 6 };
const HOLD = { upload: 1100, detection: 1300, cropping: 1100, tiling: 1300,
               preprocess: 1400, classify: 1500, page: 2200, results: 0 };
const MAX_FILES = 20;

const st = {
  files: [], truth: null, samples: [], ready: false, device: "",
  pages: [], steps: [], cur: 0, playing: false, paused: false, speed: 1,
  gen: 0, runId: 0, anims: new Set(), cropped: false, finished: false,
};

/* ================================================================ utils */
const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (x, d = 1) => (x * 100).toFixed(d) + "%";
const fmtB = b => b > 1048576 ? (b / 1048576).toFixed(1) + " MB" : Math.max(1, Math.round(b / 1024)) + " KB";
const el = html => { const t = document.createElement("template"); t.innerHTML = html.trim(); return t.content.firstElementChild; };
const argmax = a => a.reduce((b, v, i) => v > a[b] ? i : b, 0);
const loaded = img => (img.complete && img.naturalWidth) ? Promise.resolve() : img.decode().catch(() => {});

function q8(b64) {
  const s = atob(b64), a = new Int8Array(s.length);
  for (let i = 0; i < s.length; i++) a[i] = (s.charCodeAt(i) << 24) >> 24;
  return a;
}

function A(node, kf, opt, g) {               // pausable, speed-aware animation
  const a = node.animate(kf, Object.assign({ fill: "both", easing: "cubic-bezier(.2,.75,.2,1)" }, opt));
  a.playbackRate = st.speed;
  if (st.paused) a.pause();
  st.anims.add(a);
  return a.finished.then(() => { st.anims.delete(a); if (g !== st.gen) throw CANCEL; },
                         () => { st.anims.delete(a); throw CANCEL; });
}
function sleep(ms, g) {                      // pausable, speed-aware delay
  return new Promise((res, rej) => {
    let left = ms, last = performance.now();
    const f = now => {
      if (g !== st.gen) return rej(CANCEL);
      if (!st.paused) left -= (now - last) * st.speed;
      last = now;
      left <= 0 ? res() : requestAnimationFrame(f);
    };
    requestAnimationFrame(f);
  });
}
function waitUntil(cond, g) {
  return new Promise((res, rej) => {
    const f = () => { if (g !== st.gen) return rej(CANCEL); cond() ? res() : setTimeout(f, 90); };
    f();
  });
}
async function countUp(node, to, ms, g, fmt = v => Math.round(v)) {
  let el0 = 0, last = performance.now();
  return new Promise((res, rej) => {
    const f = now => {
      if (g !== st.gen) return rej(CANCEL);
      if (!st.paused) el0 += (now - last) * st.speed;
      last = now;
      const k = Math.min(1, el0 / ms), e = 1 - Math.pow(1 - k, 3);
      node.textContent = fmt(to * e);
      k < 1 ? requestAnimationFrame(f) : res();
    };
    requestAnimationFrame(f);
  });
}
const showFact = (f, g) => { if (g === st.gen && f) f.classList.add("in"); };
async function factsIn(nodes, g, gap = 260) { for (const f of nodes) { showFact(f, g); await sleep(gap, g); } }

/* ================================================================ icons */
const ICON = {
  Tantra: `<svg viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linejoin="round"><circle cx="32" cy="32" r="27"/><path d="M32 10 51 43H13z"/><path d="M32 54 13 21h38z"/><circle cx="32" cy="32" r="4" fill="currentColor"/></svg>`,
  astrology: `<svg viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.6"><rect x="8" y="8" width="48" height="48" rx="3"/><path d="M8 20h48M8 44h48M20 8v48M44 8v48"/><path d="M20 20h24v24H20z" fill="currentColor" opacity=".25"/><circle cx="32" cy="32" r="5"/></svg>`,
  literature: `<svg viewBox="0 0 64 64" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round"><path d="M6 20c0-4 3-6 7-6h38c4 0 7 2 7 6v24c0 4-3 6-7 6H13c-4 0-7-2-7-6z"/><path d="M14 24h36M14 30h30M14 36h36M14 42h24"/><circle cx="10" cy="32" r="1.6" fill="currentColor"/></svg>`,
};

/* ================================================================ status */
async function pollStatus() {
  const pill = $("#status");
  try {
    const r = await fetch("/api/status", { cache: "no-store" });
    const s = await r.json();
    if (s.error) {
      pill.className = "status err"; $(".txt", pill).textContent = "Model failed to load";
      msg("The model could not be loaded: " + s.error); return;
    }
    if (s.ready) {
      st.ready = true; st.device = s.device || "";
      pill.className = "status ok";
      $(".txt", pill).textContent = `Model ready · ${s.device}`;
      st.samples = s.samples || [];
      renderSamples(); updateStart(); return;
    }
    $(".txt", pill).textContent = "Loading DINOv2 + saved model…";
  } catch (e) {
    $(".txt", pill).textContent = "Waiting for server…";
  }
  setTimeout(pollStatus, 1200);
}

/* ================================================================ upload */
function msg(text, kind = "") {
  const box = $("#uploadMsg");
  const m = el(`<div class="msg ${kind}">${esc(text)}</div>`);
  box.appendChild(m);
  setTimeout(() => m.remove(), 9000);
}

function addFiles(list, truth = null) {
  for (const f of list) {
    const ok = /^image\/(jpeg|png)$/.test(f.type) || /\.(jpe?g|png)$/i.test(f.name);
    if (!ok) { msg(`${f.name} — unsupported format (JPG, JPEG or PNG only).`); continue; }
    if (f.size === 0) { msg(`${f.name} — the file is empty.`); continue; }
    if (st.files.length >= MAX_FILES) { msg(`Only ${MAX_FILES} pages per run — ${f.name} was not added.`); continue; }
    const item = { file: f, name: f.name, size: f.size, url: URL.createObjectURL(f), w: 0, h: 0, bad: false };
    st.files.push(item);
    const im = new Image();
    im.onload = () => { item.w = im.naturalWidth; item.h = im.naturalHeight; renderFiles(); };
    im.onerror = () => { item.bad = true; renderFiles(); };
    im.src = item.url;
  }
  st.truth = truth;
  renderFiles();
}

function renderFiles() {
  const L = $("#fileList");
  $("#fileCount").textContent = st.files.length;
  if (!st.files.length) { L.innerHTML = `<p class="empty">No pages yet.</p>`; updateStart(); return; }
  L.innerHTML = "";
  st.files.forEach((f, i) => {
    const dims = f.bad ? "cannot be decoded" : f.w ? `${f.w} × ${f.h} px` : "reading…";
    const row = el(`<div class="file"><img alt=""><div style="min-width:0"><div class="nm"></div>
      <div class="mt">${dims} · ${fmtB(f.size)}</div></div><button class="x" title="Remove">×</button></div>`);
    $("img", row).src = f.url;
    $(".nm", row).textContent = `${i + 1}. ${f.name}`;
    $(".x", row).onclick = () => { URL.revokeObjectURL(f.url); st.files.splice(i, 1); if (!st.files.length) st.truth = null; renderFiles(); };
    L.appendChild(row);
  });
  if (st.files.length > 10) msgOnce("Tip: 5–10 pages is the sweet spot; more pages take longer to animate.");
  updateStart();
}
let _tip = false;
function msgOnce(t) { if (!_tip) { _tip = true; msg(t, "info"); } }

function updateStart() {
  const b = $("#startBtn");
  b.disabled = !st.ready || !st.files.length;
  b.textContent = !st.ready ? "Loading model…" : st.files.length ? `Start Processing · ${st.files.length} page${st.files.length > 1 ? "s" : ""}` : "Start Processing";
}

function renderSamples() {
  const box = $("#sampleList");
  const s = st.samples;
  if (!s.length) { box.innerHTML = `<p class="muted">No held-out samples with raw photographs were found on this machine.</p>`; return; }
  const pick = [], seen = new Set();
  const add = x => { if (x && !seen.has(x.id) && pick.length < 6) { pick.push(x); seen.add(x.id); } };
  add(s.find(x => x.hero));
  for (const c of CLASSES) add(s.find(x => x.label === c && x.cached_pred === c));
  add(s.find(x => x.cached_pred !== x.label));
  s.forEach(add);
  box.innerHTML = "";
  for (const x of pick) {
    const b = el(`<button class="sample" type="button"><span class="chip c-${x.label}">${x.label}</span>
      <span>${x.id}${x.hero ? " ★" : ""}<small>${x.pages} pages · catalogue label</small></span></button>`);
    b.onclick = () => loadSample(x, b);
    box.appendChild(b);
  }
}

async function loadSample(x, btn) {
  const n = Math.min(x.pages, 8);
  const idx = [...new Set(Array.from({ length: n }, (_, k) => Math.round(k * (x.pages - 1) / Math.max(1, n - 1))))];
  btn.disabled = true;
  try {
    const files = [];
    for (const i of idx) {
      const r = await fetch(`/api/sample?id=${encodeURIComponent(x.id)}&i=${i}`);
      if (!r.ok) throw new Error("sample page " + (i + 1));
      const name = decodeURIComponent(r.headers.get("X-Filename") || `${x.id}_page${i + 1}.jpg`);
      files.push(new File([await r.blob()], name, { type: "image/jpeg" }));
    }
    st.files.forEach(f => URL.revokeObjectURL(f.url));
    st.files = [];
    $("#croppedChk").checked = false;
    addFiles(files, { id: x.id, label: x.label });
    msg(`Loaded ${idx.length} of ${x.pages} pages of ${x.id} — held out from training; catalogue label: ${x.label}.`, "info");
  } catch (e) {
    msg("Could not load the sample: " + e.message);
  } finally { btn.disabled = false; }
}

/* ================================================================ run */
function start() {
  if (!st.files.length) { msg("Add at least one page first."); return; }
  const usable = st.files.filter(f => !f.bad);
  if (!usable.length) { msg("None of the selected files can be decoded as images."); return; }
  st.cropped = $("#croppedChk").checked;
  st.runId++;
  st.pages = st.files.map((f, i) => ({ i, name: f.name, file: f.file, url: f.url, size: f.size,
                                       w: f.w, h: f.h, ev: {}, status: "queued", error: null, t0: 0 }));
  st.steps = [{ kind: "upload" }];
  st.pages.forEach((p, i) => ORDER.forEach(k => st.steps.push({ kind: k, page: i })));
  st.steps.push({ kind: "results" });
  st.finished = false;
  $("#upload").classList.add("hidden");
  $("#theatre").classList.remove("hidden");
  $("#pageStrip").innerHTML = "";
  drawStrip();
  window.scrollTo({ top: 0, behavior: "smooth" });
  st.playing = true;
  goTo(0);
  processAll(st.runId);
}

async function processAll(run) {
  for (const p of st.pages) {
    if (run !== st.runId) return;
    p.status = "running"; p.t0 = performance.now(); drawStrip();
    try { await processOne(p, run); }
    catch (e) { if (!p.error) p.error = { stage: "error", at: "upload", code: "net", message: "Could not reach the model server: " + e.message }; }
    if (run !== st.runId) return;
    p.status = p.error ? "error" : "done";
    drawStrip();
  }
}

async function processOne(p, run) {
  const r = await fetch(`/api/process?cropped=${st.cropped ? 1 : 0}`, {
    method: "POST", body: p.file,
    headers: { "X-Filename": encodeURIComponent(p.name), "Content-Type": "application/octet-stream" },
  });
  if (!r.ok) {
    let m = "Server error " + r.status;
    try { m = (await r.json()).error || m; } catch (_) { /* keep */ }
    p.error = { stage: "error", at: "upload", code: "http", message: m };
    return;
  }
  const rd = r.body.getReader(), dec = new TextDecoder();
  let buf = "";
  for (;;) {
    const { value, done } = await rd.read();
    if (done) break;
    if (run !== st.runId) { rd.cancel(); return; }
    buf += dec.decode(value, { stream: true });
    let k;
    while ((k = buf.indexOf("\n")) >= 0) {
      const line = buf.slice(0, k); buf = buf.slice(k + 1);
      if (!line.trim()) continue;
      const ev = JSON.parse(line);
      ev._ms = Math.round(performance.now() - p.t0);
      p.ev[ev.stage] = ev;
      if (ev.stage === "error") p.error = ev;
    }
  }
  if (!p.ev.done && !p.error) p.error = { stage: "error", at: "classification", code: "cut", message: "The server closed the connection before finishing this page." };
}

/* ================================================================ steps */
function stepState(s) {
  if (s.kind === "upload") return "ready";
  if (s.kind === "results") return st.pages.every(p => p.status === "done" || p.status === "error") ? "ready" : "wait";
  const p = st.pages[s.page];
  if (p.error) {
    const ei = ORDER.indexOf(ERR_AT[p.error.at] || "detection"), si = ORDER.indexOf(s.kind);
    if (si === ei) return "ready";
    if (si > ei) return "skip";
  }
  return p.ev[NEED[s.kind]] ? "ready" : "wait";
}
function nextIdx(from, dir) {
  let i = from + dir;
  while (i >= 0 && i < st.steps.length && stepState(st.steps[i]) === "skip") i += dir;
  return (i < 0 || i >= st.steps.length) ? from : i;
}

function cancelAll() {
  st.gen++;
  st.anims.forEach(a => { try { a.cancel(); } catch (_) { /* gone */ } });
  st.anims.clear();
  $$(".ghost").forEach(n => n.remove());
}
function goTo(i) {
  cancelAll();
  st.paused = false;
  st.finished = false;
  st.cur = Math.max(0, Math.min(i, st.steps.length - 1));
  updateChrome();
  direct(st.gen);
}
function setPlaying(on) {
  st.playing = on;
  st.paused = !on;
  st.anims.forEach(a => { try { on ? a.play() : a.pause(); } catch (_) { /* gone */ } });
  updateChrome();
}

async function direct(g) {
  try {
    for (;;) {
      const s = st.steps[st.cur];
      updateChrome();
      if (stepState(s) === "wait") {
        showWaiting(s, g);
        await waitUntil(() => stepState(s) !== "wait", g);
        hideWaiting();
      }
      if (stepState(s) === "skip") { const n = nextIdx(st.cur, 1); if (n === st.cur) return; st.cur = n; continue; }
      await render(s, g);
      updateChrome();
      if (st.cur >= st.steps.length - 1) { st.finished = true; st.playing = false; st.paused = false; updateChrome(); return; }
      await waitUntil(() => st.playing, g);
      await sleep(HOLD[s.kind] || 1200, g);
      const n = nextIdx(st.cur, 1);
      if (n === st.cur) { st.finished = true; st.playing = false; updateChrome(); return; }
      st.cur = n;
    }
  } catch (e) {
    if (e !== CANCEL) { console.error(e); setCap("Something went wrong", "", "The page hit an unexpected error while drawing this step: " + e.message); }
  }
}

let _waitT = null;
function showWaiting(s, g) {
  const w = $("#waiting");
  w.classList.remove("hidden");
  const label = s.kind === "results" ? "the last pages" : `page ${s.page + 1}`;
  const t0 = performance.now();
  clearInterval(_waitT);
  const upd = () => { $(".txt", w).textContent = `The model is still working on ${label} — ${((performance.now() - t0) / 1000).toFixed(1)} s. The animation waits for the real result.`; };
  upd(); _waitT = setInterval(() => { if (g !== st.gen) { clearInterval(_waitT); w.classList.add("hidden"); } else upd(); }, 200);
  const p = s.page != null ? st.pages[s.page] : null;
  setCap(p ? `Page ${s.page + 1} of ${st.pages.length}` : "All pages", "Waiting for the <em>model</em>…",
    "Nothing is shown until the server has really finished this stage.");
  $("#stage").innerHTML = "";
}
function hideWaiting() { clearInterval(_waitT); $("#waiting").classList.add("hidden"); }

function updateChrome() {
  const s = st.steps[st.cur];
  if (!s) return;
  const pi = PILL[s.kind];
  $$("#timeline li").forEach((li, i) => { li.classList.toggle("on", i === pi); li.classList.toggle("past", i < pi); });
  $("#prevBtn").disabled = nextIdx(st.cur, -1) === st.cur;
  $("#nextBtn").disabled = nextIdx(st.cur, 1) === st.cur;
  $("#playBtn").classList.toggle("paused", !st.playing);
  $$(".pg").forEach((b, i) => b.classList.toggle("cur", s.page === i));
}

function drawStrip() {
  const box = $("#pageStrip");
  if (box.children.length !== st.pages.length) {
    box.innerHTML = "";
    st.pages.forEach((p, i) => {
      const b = el(`<button class="pg" title="Page ${i + 1}: ${esc(p.name)}"><img alt=""><span class="n">${i + 1}</span><span class="st"></span></button>`);
      $("img", b).src = p.url;
      b.onclick = () => { const k = st.steps.findIndex(s => s.page === i && stepState(s) !== "skip"); if (k >= 0) goTo(k); };
      box.appendChild(b);
    });
  }
  const cur = st.steps[st.cur];
  st.pages.forEach((p, i) => { box.children[i].className = "pg " + p.status + (cur && cur.page === i ? " cur" : ""); });
}

function setCap(step, title, text) {
  $("#capStep").textContent = step;
  $("#capTitle").innerHTML = title;
  $("#capMsg").textContent = text;
}

async function render(s, g) {
  hideWaiting();
  $("#stage").innerHTML = "";
  if (s.kind === "upload") return rUpload(g);
  if (s.kind === "results") return rResults(g);
  const p = st.pages[s.page];
  if (p.error && ERR_AT[p.error.at] === s.kind) return rError(p, g);
  return ({ detection: rDetect, cropping: rCrop, tiling: rTile, preprocess: rPre, classify: rClassify, page: rPage })[s.kind](p, g);
}
const pageTag = p => `Page ${p.i + 1} of ${st.pages.length}`;
const px = o => ({ left: o.left + "px", top: o.top + "px", width: o.width + "px", height: o.height + "px" });

/* ================================================================ 1 upload */
async function rUpload(g) {
  const n = st.pages.length, bytes = st.pages.reduce((a, p) => a + p.size, 0);
  setCap("All pages", "Your manuscript, <em>received</em>", "Your manuscript images have been uploaded successfully.");
  const wrap = el(`<div class="split"><div><div class="tiles-out" style="grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:14px;margin:0"></div></div>
    <div class="facts">
      <div class="fact"><div class="k">pages uploaded</div><div class="v"><span class="counter" id="upN">0</span></div></div>
      <div class="fact"><div class="k">total size</div><div class="v">${fmtB(bytes)}</div></div>
      <div class="fact"><div class="k">mode</div><div class="v">${st.cropped ? "Already-cropped leaves<br><small>leaf detection skipped</small>" : "Raw photographs<br><small>the leaf will be found automatically</small>"}</div></div>
      <div class="fact note"><div class="v">Pages go to the local model server one at a time. Each stage below plays only after the server has finished that stage for real.</div></div>
    </div></div>`);
  $("#stage").appendChild(wrap);
  const grid = $(".tiles-out", wrap);
  const cards = st.pages.map(p => {
    const c = el(`<div style="background:rgba(247,244,239,.07);border-radius:18px;padding:8px;opacity:0">
      <img style="width:100%;aspect-ratio:4/3;object-fit:cover;border-radius:12px;display:block" alt="">
      <div style="font-size:12px;font-weight:700;margin-top:6px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis"></div>
      <div style="font-size:11.5px;color:var(--mustard-3)">${p.w ? p.w + " × " + p.h + " px · " : ""}${fmtB(p.size)}</div></div>`);
    $("img", c).src = p.url;
    $("div", c).textContent = `${p.i + 1}. ${p.name}`;
    grid.appendChild(c);
    return c;
  });
  const facts = $$(".fact", wrap);
  showFact(facts[0], g);
  await Promise.all([
    countUp($("#upN"), n, 300 + 120 * n, g),
    ...cards.map((c, k) => sleep(110 * k, g).then(() => A(c, [{ opacity: 0, transform: "translate(-40px,30px) rotate(-4deg) scale(.9)" }, { opacity: 1, transform: "none" }], { duration: 650 }, g))),
  ]);
  await factsIn(facts.slice(1), g, 220);
}

/* ================================================================ 2 detection */
function frameHTML(src, W, H, extra = "") {
  return `<div class="frame"><img src="${src}" alt="">${extra}<svg class="ov" viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"></svg></div>`;
}
function boxSVG(svg, W, H, b, opts = {}) {
  const [x0, y0, x1, y1] = b, sw = Math.max(W, H) / 220;
  svg.innerHTML = `<path class="dim" d="M0 0H${W}V${H}H0Z M${x0} ${y0}V${y1}H${x1}V${y0}Z" fill-rule="evenodd" fill="rgba(42,10,7,.62)" opacity="${opts.dim ?? 0}"/>
    <rect class="bx" x="${x0}" y="${y0}" width="${x1 - x0}" height="${y1 - y0}" rx="${sw * 1.5}" fill="none" stroke="#E7B865" stroke-width="${sw}"/>`;
  const r = $(".bx", svg), per = 2 * ((x1 - x0) + (y1 - y0));
  r.style.strokeDasharray = per;
  r.style.strokeDashoffset = opts.drawn ? 0 : per;
  return { rect: r, per, dim: $(".dim", svg) };
}

async function rDetect(p, g) {
  const rec = p.ev.received, d = p.ev.detection;
  if (d.skipped) {
    setCap(pageTag(p), "Detection <em>skipped</em>", "You marked these pages as already cropped, so the whole image is treated as the leaf.");
    const w = el(`<div class="split">${frameHTML(rec.image, rec.w, rec.h)}<div class="facts">
      <div class="fact in"><div class="k">image</div><div class="v">${rec.w} × ${rec.h} px</div></div>
      <div class="fact in note"><div class="v">Leaf detection is not run. If this page is really a full photograph, untick the box and run again.</div></div></div></div>`);
    $("#stage").appendChild(w);
    await A($(".frame", w), [{ opacity: 0 }, { opacity: 1 }], { duration: 500 }, g);
    return;
  }
  setCap(pageTag(p), "Scanning for the <em>palm leaf</em>…", "The detector looks for the leaf's tan colour, then tests every candidate region.");
  const [x0, y0] = d.box, W = rec.w, H = rec.h, inf = d.info;
  const w = el(`<div class="split">
    ${frameHTML(rec.image, W, H, `<img class="mask" src="${d.mask}" alt=""><div class="scan"></div><div class="tagbox">Palm Leaf Detected</div>`)}
    <div class="facts">
      <div class="fact"><div class="k">colour rule (HSV)</div><div class="v">hue ${d.rule.hue[0]}–${d.rule.hue[1]} <small>· S ≥ ${d.rule.s_min} · V ≥ ${d.rule.v_min}</small></div></div>
      <div class="fact"><div class="k">leaf-coloured pixels</div><div class="v">${pct(d.cover)} <small>of frame${d.resplit ? " · Otsu re-split used" : ""}</small></div></div>
      <div class="fact"><div class="k">candidate regions</div><div class="v">${inf.n_bands}</div></div>
      <div class="fact good"><div class="k">hue purity (needs ≥ ${d.rule.min_purity})</div><div class="v">${inf.purity.toFixed(2)}</div></div>
      <div class="fact"><div class="k">leaf shape</div><div class="v">${inf.ar.toFixed(2)} : 1 <small>· ${pct(inf.h_frac, 0)} of frame height</small></div></div>
      <div class="fact"><div class="k">detection time</div><div class="v">${d.ms} ms <small>· palm_v2.find_leaf</small></div></div>
    </div></div>`);
  $("#stage").appendChild(w);
  const fr = $(".frame", w), mask = $(".mask", fr), scan = $(".scan", fr), tag = $(".tagbox", fr);
  await loaded($("img", fr));
  const { rect, per, dim } = boxSVG($("svg", fr), W, H, d.box);
  const facts = $$(".fact", w);
  await A(fr, [{ opacity: 0, transform: "scale(.97)" }, { opacity: 1, transform: "none" }], { duration: 500 }, g);
  showFact(facts[0], g);
  await Promise.all([
    A(scan, [{ top: "-90px" }, { top: "100%" }], { duration: 1700, easing: "linear" }, g),
    A(mask, [{ opacity: .9, clipPath: "inset(0 0 100% 0)" }, { opacity: .9, clipPath: "inset(0 0 0% 0)" }], { duration: 1700, easing: "linear" }, g),
  ]);
  showFact(facts[1], g); showFact(facts[2], g);
  await A(mask, [{ opacity: .9 }, { opacity: .18 }], { duration: 500 }, g);
  await A(rect, [{ strokeDashoffset: per }, { strokeDashoffset: 0 }], { duration: 1000 }, g);
  showFact(facts[3], g);
  tag.style.left = (x0 / W * 100) + "%";
  tag.style.top = (y0 / H * 100) + "%";
  await Promise.all([
    A(dim, [{ opacity: 0 }, { opacity: 1 }], { duration: 600 }, g),
    A(tag, [{ opacity: 0, transform: "translate(0,-80%) scale(.8)" }, { opacity: 1, transform: "translate(0,-130%)" }], { duration: 450 }, g),
  ]);
  setCap(pageTag(p), "Palm Leaf <em>Detected</em>", `One region passed every test: hue purity ${inf.purity.toFixed(2)}, ${inf.ar.toFixed(1)} times longer than tall.`);
  await factsIn(facts.slice(4), g, 220);
}

/* ================================================================ 3 cropping */
async function rCrop(p, g) {
  const rec = p.ev.received, d = p.ev.detection, c = p.ev.crop, W = rec.w, H = rec.h;
  setCap(pageTag(p), "Extracting the <em>palm-leaf</em> region…", "Everything outside the box — colour chart, ruler, cloth — is cut away at full resolution.");
  const kept = (c.w * c.h) / (W * H);
  const w = el(`<div class="crop-layout">
    <div class="orig"><p class="label-row"><span>Original photograph</span><span>${W} × ${H} px</span></p>${frameHTML(rec.image, W, H)}</div>
    <div class="facts">
      <div class="fact"><div class="k">before</div><div class="v">${W} × ${H} px</div></div>
      <div class="fact"><div class="k">after</div><div class="v">${c.w} × ${c.h} px</div></div>
      <div class="fact"><div class="k">pixels kept</div><div class="v">${pct(kept)} <small>· the rest was background</small></div></div>
      <div class="fact"><div class="k">leaf aspect</div><div class="v">${(c.w / c.h).toFixed(2)} : 1</div></div>
    </div>
    <div><p class="label-row"><span>Cropped leaf</span><span>${c.w} × ${c.h} px</span></p><div class="cropbox"><img src="${c.crop}" alt=""></div></div>
  </div>`);
  const stage = $("#stage");
  stage.appendChild(w);
  const fr = $(".frame", w), cimg = $(".cropbox img", w);
  await Promise.all([loaded($("img", fr)), loaded(cimg)]);
  boxSVG($("svg", fr), W, H, d.box, { dim: 1, drawn: true });
  const facts = $$(".fact", w);
  await A(fr, [{ opacity: 0 }, { opacity: 1 }], { duration: 400 }, g);
  showFact(facts[0], g);
  await sleep(300, g);
  const sr = stage.getBoundingClientRect(), fb = fr.getBoundingClientRect(), tb = cimg.getBoundingClientRect();
  const [x0, y0, x1, y1] = d.box;
  const from = { left: fb.left - sr.left + x0 / W * fb.width, top: fb.top - sr.top + y0 / H * fb.height,
                 width: (x1 - x0) / W * fb.width, height: (y1 - y0) / H * fb.height };
  const to = { left: tb.left - sr.left, top: tb.top - sr.top, width: tb.width, height: tb.height };
  const ghost = el(`<img class="ghost" alt="">`);
  ghost.src = c.crop;
  stage.appendChild(ghost);
  await A(ghost, [px(from), Object.assign(px(from), { offset: .15, transform: "scale(1.06)" }), Object.assign(px(to), { transform: "none" })], { duration: 1300, easing: "cubic-bezier(.6,.05,.25,1)" }, g);
  cimg.style.opacity = 1;
  ghost.remove();
  setCap(pageTag(p), "Leaf <em>extracted</em>", `Before: ${W} × ${H} px photograph. After: ${c.w} × ${c.h} px of leaf only.`);
  await factsIn(facts.slice(1), g, 240);
}

/* ================================================================ 4 tiling */
async function rTile(p, g) {
  const c = p.ev.crop, t = p.ev.tiling, n = t.boxes.length, keep = new Set(t.kept_idx);
  setCap(pageTag(p), "Dividing the manuscript into <em>tiles</em>…", `A square window as tall as the leaf (${t.side} px) slides along it, half a tile at a time.`);
  const w = el(`<div class="tile-layout">
    <div><p class="label-row"><span>Cropped leaf · ${c.w} × ${c.h} px</span><span id="tCount">window 0 / ${n}</span></p>
      ${frameHTML(c.crop, c.w, c.h)}
      <div class="tiles-out"></div></div>
    <div class="facts">
      <div class="fact"><div class="k">tile side = leaf height</div><div class="v">${t.side} × ${t.side} px</div></div>
      <div class="fact"><div class="k">stride</div><div class="v">${t.stride} px <small>· ${pct(t.overlap, 0)} overlap</small></div></div>
      <div class="fact"><div class="k">tiles kept</div><div class="v"><span class="counter" id="tKept">0</span> <small>of ${n} windows</small></div></div>
      <div class="fact"><div class="k">dropped as blank</div><div class="v"><span id="tDrop">0</span> <small>· pixel std &lt; ${t.min_std}</small></div></div>
      <div class="fact note"><div class="v">At most ${t.max_tiles} tiles per page${t.capped ? " — this page hit the cap" : ""}. Each tile is later resized to 224 × 224 for the model.</div></div>
    </div></div>`);
  const stage = $("#stage");
  stage.appendChild(w);
  const fr = $(".frame", w), svg = $("svg", fr), out = $(".tiles-out", w), facts = $$(".fact", w);
  await loaded($("img", fr));
  await A(fr, [{ opacity: 0 }, { opacity: 1 }], { duration: 350 }, g);
  facts.slice(0, 4).forEach(f => showFact(f, g));
  const NS = "http://www.w3.org/2000/svg", sw = Math.min(c.w, c.h) / 45;
  const mk = (tag, a) => { const e = document.createElementNS(NS, tag); for (const k in a) e.setAttribute(k, a[k]); return e; };
  const [w0x0, w0y0, w0x1, w0y1] = t.boxes[0];
  const win = mk("rect", { x: 0, y: 0, width: w0x1 - w0x0, height: w0y1 - w0y0, fill: "rgba(231,184,101,.18)", stroke: "#F1D29B", "stroke-width": sw * 1.6 });
  svg.appendChild(win);
  const step = Math.max(70, Math.min(260, 2600 / n));
  let kept = 0, drop = 0, last = [0, 0];
  for (let i = 0; i < n; i++) {
    const [bx0, by0, bx1, by1] = t.boxes[i];
    await A(win, [{ transform: `translate(${last[0]}px,${last[1]}px)` }, { transform: `translate(${bx0}px,${by0}px)` }], { duration: step * .7 }, g);
    last = [bx0, by0];
    const ok = keep.has(i);
    const r = mk("rect", { x: bx0, y: by0, width: bx1 - bx0, height: by1 - by0,
                           fill: ok ? "none" : "rgba(42,10,7,.55)", stroke: i % 2 ? "#D9A24E" : "#F7F4EF", "stroke-width": sw, "stroke-opacity": .9 });
    svg.insertBefore(r, win);
    if (!ok) {
      const tx = mk("text", { x: bx0 + (bx1 - bx0) / 2, y: by0 + (by1 - by0) / 2, fill: "#F1D29B", "font-size": Math.min(c.w, c.h) / 6, "text-anchor": "middle", "font-weight": 800 });
      tx.textContent = "blank";
      svg.insertBefore(tx, win);
    }
    ok ? kept++ : drop++;
    $("#tKept").textContent = kept; $("#tDrop").textContent = drop;
    $("#tCount").textContent = `window ${i + 1} / ${n}`;
    await sleep(step * .3, g);
  }
  win.remove();
  setCap(pageTag(p), `${t.kept_idx.length} tiles, <em>cut out</em>`, "Each kept window becomes its own image. These are the exact tiles the model will read.");
  const thumbs = t.kept_idx.map((bi, k) => {
    const b = el(`<button class="tthumb" style="opacity:0"><img alt=""><span class="i">${k + 1}</span></button>`);
    $("img", b).src = t.tiles[k];
    b.onclick = e => showTile(p, k, e.currentTarget);
    out.appendChild(b);
    return b;
  });
  await Promise.all(thumbs.map(b => loaded($("img", b))));
  const sr = stage.getBoundingClientRect(), fb = fr.getBoundingClientRect();
  await Promise.all(t.kept_idx.map((bi, k) => sleep(Math.min(70, 1400 / thumbs.length) * k, g).then(async () => {
    const [bx0, by0, bx1, by1] = t.boxes[bi], tb = thumbs[k].getBoundingClientRect();
    const gh = el(`<img class="ghost" alt="">`); gh.src = t.tiles[k];
    stage.appendChild(gh);
    const from = { left: fb.left - sr.left + bx0 / c.w * fb.width, top: fb.top - sr.top + by0 / c.h * fb.height, width: (bx1 - bx0) / c.w * fb.width, height: (by1 - by0) / c.h * fb.height };
    const to = { left: tb.left - sr.left, top: tb.top - sr.top, width: tb.width, height: tb.height };
    try { await A(gh, [px(from), px(to)], { duration: 750, easing: "cubic-bezier(.5,.1,.25,1)" }, g); }
    finally { gh.remove(); }
    thumbs[k].style.opacity = 1;
  })));
  showFact(facts[4], g);
}

/* ================================================================ 5 preprocessing */
async function rPre(p, g) {
  const t = p.ev.tiling, pr = p.ev.preprocess;
  const stds = t.kept_idx.map(i => t.stds[i]), f = argmax(stds);
  const m = pr.mean.map(v => v.toFixed(3)).join(", "), s = pr.std.map(v => v.toFixed(3)).join(", ");
  setCap(pageTag(p), "Preparing image patches for <em>AI classification</em>…", "The exact transform used when the dataset was encoded: Resize → ToTensor → Normalize.");
  const w = el(`<div>
    <div class="pre-row">
      <div class="pre-step"><div class="pic"><img src="${t.tiles[f]}" alt=""></div><h4>Tile ${f + 1} · ${t.side} × ${t.side} px</h4><p>Straight out of tiling (the most-written tile on this page).</p></div>
      <div class="pre-step"><div class="pic"><img src="${pr.resized[f]}" alt=""><div class="patchgrid"></div></div><h4>Resize → ${pr.size} × ${pr.size}</h4><p><code>transforms.Resize((${pr.size}, ${pr.size}))</code> — every tile, whatever its size.</p></div>
      <div class="pre-step"><div class="pic"><img src="${pr.resized[f]}" alt=""><div style="position:absolute;right:8px;bottom:8px;background:var(--maroon-2);color:var(--mustard-2);border-radius:999px;padding:5px 10px;font:800 12px var(--sans);line-height:1">÷ 255 → 0…1</div></div><h4>ToTensor</h4><p>Pixels become a 3 × ${pr.size} × ${pr.size} array of numbers between 0 and 1. It looks the same.</p></div>
      <div class="pre-step"><div class="pic"><img src="${pr.normalised[f]}" alt=""></div><h4>Normalize</h4><p>(x − mean) / std per channel<br>mean [${m}]<br>std [${s}]<br>values now ${pr.ranges[f][0]} … ${pr.ranges[f][1]} (shown as colour, clipped ±2.5)</p></div>
    </div>
    <div class="flipgrid"></div>
    <span class="shape-chip">Batch tensor [${pr.shape.join(", ")}] → GPU</span>
    <span class="shape-chip" style="background:var(--blush);margin-left:8px;opacity:0" id="patchChip">Inside the model: 224 ÷ 14 = 16 × 16 = 256 patches per tile</span>
  </div>`);
  $("#stage").appendChild(w);
  const steps = $$(".pre-step", w), grid = $(".flipgrid", w);
  for (const [k, stp] of steps.entries()) {
    await loaded($("img", stp));
    await A(stp, [{ opacity: 0, transform: "translateX(-24px)" }, { opacity: 1, transform: "none" }], { duration: 520 }, g);
    if (k === 1) await A($(".patchgrid", stp), [{ opacity: 0 }, { opacity: 1 }, { opacity: 0 }], { duration: 1200 }, g);
    await sleep(380, g);
  }
  const flips = pr.resized.map((src, k) => {
    const d = el(`<div class="flip"><img class="a" alt=""><img class="b" alt=""></div>`);
    $(".a", d).src = src; $(".b", d).src = pr.normalised[k];
    grid.appendChild(d);
    return d;
  });
  await Promise.all(flips.map((d, k) => sleep(Math.min(60, 1200 / flips.length) * k, g).then(() =>
    A($(".b", d), [{ opacity: 0, transform: "rotateY(90deg)" }, { opacity: 1, transform: "none" }], { duration: 500 }, g))));
  await A($("#patchChip"), [{ opacity: 0 }, { opacity: 1 }], { duration: 400 }, g);
}

/* ================================================================ 6 classification */
function netSVG() {
  const cols = [
    { x: 40, n: 5, lab: "tiles" }, { x: 170, n: 0, lab: "" }, { x: 318, n: 7, lab: "1536-d" },
    { x: 400, n: 1, lab: "pool" }, { x: 470, n: 6, lab: "PCA 256" }, { x: 545, n: 1, lab: "SVM" }, { x: 612, n: 3, lab: "" },
  ];
  const ys = n => n === 1 ? [200] : Array.from({ length: n }, (_, i) => 80 + i * (240 / (n - 1)));
  const nodes = cols.map(c => ys(c.n).map(y => [c.x, y]));
  nodes[1] = [[110, 200], [230, 200]];
  let edges = "";
  const link = (a, b) => a.forEach(p => b.forEach(q => { edges += `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}"/>`; }));
  link(nodes[0], [nodes[1][0]]); link([nodes[1][1]], nodes[2]); link(nodes[2], nodes[3]); link(nodes[3], nodes[4]); link(nodes[4], nodes[5]); link(nodes[5], nodes[6]);
  const blocks = Array.from({ length: 12 }, (_, i) => `<rect class="blk" x="${117 + i * 9.6}" y="120" width="6.5" height="160" rx="3"/>`).join("");
  const dot = (p, r = 7) => `<circle class="nd" cx="${p[0]}" cy="${p[1]}" r="${r}"/>`;
  const outs = nodes[6].map((p, i) => `<g class="out" data-i="${i}"><circle cx="${p[0]}" cy="${p[1]}" r="13"/><text x="${p[0] + 20}" y="${p[1] + 4}">${CLASSES[i]}</text></g>`).join("");
  return {
    nodes,
    html: `<svg viewBox="0 0 700 400" class="net">
    <style>
      .net line{stroke:rgba(241,210,155,.16);stroke-width:1}
      .net .nd{fill:#3F0F0B;stroke:#E7B865;stroke-width:2}
      .net .blk{fill:rgba(231,184,101,.55)}
      .net text{fill:#F1D29B;font:700 12px Manrope,sans-serif}
      .net .out circle{fill:#3F0F0B;stroke:#E7B865;stroke-width:2;transition:fill .4s}
      .net .out.win circle{fill:#E7B865}
      .net .ptl{fill:#F1D29B}
    </style>
    ${edges}
    <rect x="102" y="96" width="136" height="208" rx="22" fill="rgba(63,15,11,.7)" stroke="#E7B865" stroke-width="2"/>
    ${blocks}
    <text x="170" y="86" text-anchor="middle">DINOv2 ViT-B/14</text>
    <text x="170" y="324" text-anchor="middle">frozen · 12 blocks</text>
    ${nodes[0].map(p => `<rect x="${p[0] - 12}" y="${p[1] - 12}" width="24" height="24" rx="5" fill="#EAD6BE" stroke="#E7B865"/>`).join("")}
    ${nodes[2].map(p => dot(p, 6)).join("")}${nodes[3].map(p => dot(p, 11)).join("")}${nodes[4].map(p => dot(p, 6)).join("")}${nodes[5].map(p => dot(p, 12)).join("")}
    ${outs}
    ${cols.filter(c => c.lab).map(c => `<text x="${c.x}" y="372" text-anchor="middle">${c.lab}</text>`).join("")}
    <g class="ptls"></g></svg>`,
  };
}
function particles(svg, nodes, g) {                // illustration only
  const layer = $(".ptls", svg), NS = "http://www.w3.org/2000/svg", live = [];
  const pick = a => a[Math.floor(Math.random() * a.length)];
  let last = performance.now(), acc = 0;
  const route = () => [pick(nodes[0]), nodes[1][0], nodes[1][1], pick(nodes[2]), nodes[3][0], pick(nodes[4]), nodes[5][0], pick(nodes[6])];
  const pos = (r, t) => { const seg = (r.length - 1) * t, i = Math.min(r.length - 2, Math.floor(seg)), f = seg - i; return [r[i][0] + (r[i + 1][0] - r[i][0]) * f, r[i][1] + (r[i + 1][1] - r[i][1]) * f]; };
  const f = now => {
    if (g !== st.gen || !document.body.contains(svg)) return;
    const dt = st.paused ? 0 : (now - last) * st.speed; last = now; acc += dt;
    while (acc > 110) { acc -= 110; const c = document.createElementNS(NS, "circle"); c.setAttribute("r", 3.2); c.setAttribute("class", "ptl"); layer.appendChild(c); live.push({ c, r: route(), t: 0 }); }
    for (let i = live.length - 1; i >= 0; i--) {
      const q = live[i]; q.t += dt / 1900;
      if (q.t >= 1) { q.c.remove(); live.splice(i, 1); continue; }
      const [x, y] = pos(q.r, q.t); q.c.setAttribute("cx", x); q.c.setAttribute("cy", y); q.c.setAttribute("opacity", Math.sin(Math.PI * q.t));
    }
    requestAnimationFrame(f);
  };
  requestAnimationFrame(f);
}
function barcode(cv, arr) {
  cv.width = arr.length; cv.height = 34;
  const x = cv.getContext("2d");
  x.clearRect(0, 0, cv.width, cv.height);
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i] / 127;
    x.fillStyle = v >= 0 ? `rgba(231,184,101,${Math.abs(v)})` : `rgba(221,189,182,${Math.abs(v)})`;
    x.fillRect(i, 0, 1, 34);
  }
}
async function pcaChart(cv, vals, g, ms = 900, light = false) {
  cv.width = vals.length * 2; cv.height = 90;
  const x = cv.getContext("2d"), mx = Math.max(...vals.map(Math.abs)) || 1;
  const draw = k => {
    x.clearRect(0, 0, cv.width, cv.height);
    x.fillStyle = light ? "rgba(90,26,18,.25)" : "rgba(241,210,155,.25)"; x.fillRect(0, 44.5, cv.width, 1);
    for (let i = 0; i < vals.length; i++) {
      const h = vals[i] / mx * 42 * k;
      x.fillStyle = vals[i] >= 0 ? (light ? "#5A1A12" : "#E7B865") : (light ? "#D9A24E" : "#DDBDB6");
      x.fillRect(i * 2, h >= 0 ? 45 - h : 45, 1.4, Math.abs(h));
    }
  };
  if (g == null) { draw(1); return; }
  let t = 0, last = performance.now();
  return new Promise((res, rej) => {
    const f = now => { if (g !== st.gen) return rej(CANCEL); if (!st.paused) t += (now - last) * st.speed; last = now; const k = Math.min(1, t / ms); draw(1 - Math.pow(1 - k, 3)); k < 1 ? requestAnimationFrame(f) : res(); };
    requestAnimationFrame(f);
  });
}
function bars3(probs, light = false) {
  const k = argmax(probs);
  return `<div class="bars3 ${light ? "light" : ""}">${CLASSES.map((c, i) => `<div class="bar3 ${i === k ? "win" : ""}"><span>${c}</span><div class="tr"><div class="fl" data-w="${probs[i]}"></div></div><span class="vv">${pct(probs[i])}</span></div>`).join("")}</div>`;
}
async function fillBars(root, g, ms = 700) {
  await Promise.all($$(".fl", root).map(f => A(f, [{ width: "0%" }, { width: (parseFloat(f.dataset.w) * 100) + "%" }], { duration: ms }, g)));
}
function setBarsNow(root) { $$(".fl", root).forEach(f => { f.style.width = (parseFloat(f.dataset.w) * 100) + "%"; }); }

async function rClassify(p, g) {
  const t = p.ev.tiling, c = p.ev.classify, n = t.kept_idx.length;
  setCap(pageTag(p), "The trained model <em>reads</em> each tile", `Frozen DINOv2 turns every tile into ${c.dim} numbers; the saved PCA + SVM turns the page into three probabilities.`);
  const net = netSVG();
  const w = el(`<div class="cls-layout">
    <div class="queue"></div>
    <div class="netbox"><span class="illus">Illustration · inference with the already-trained model — nothing is trained here</span>${net.html}
      <p style="margin:6px 6px 2px;font-size:12.5px;color:var(--mustard-3);line-height:1.4">Real timing: DINOv2 processed ${n} tiles in ${c.ms_model} ms on ${esc(st.device || "this machine")}.</p></div>
    <div class="inspect"></div></div>`);
  $("#stage").appendChild(w);
  const queue = $(".queue", w), insp = $(".inspect", w), svg = $("svg", w);
  const qs = t.tiles.map((src, k) => { const b = el(`<button class="tthumb"><img alt=""><span class="i">${k + 1}</span></button>`); $("img", b).src = src; b.onclick = e => showTile(p, k, e.currentTarget); queue.appendChild(b); return b; });
  particles(svg, net.nodes, g);
  await A($(".netbox", w), [{ opacity: 0 }, { opacity: 1 }], { duration: 400 }, g);

  insp.innerHTML = `<div class="card-d"><div class="k" id="iTitle">tile 1 — what DINOv2 sees</div><div class="pmap-row"><img class="t" alt=""><img class="pmap" alt=""></div>
      <div style="font-size:11.5px;color:var(--mustard-3);margin-top:6px;line-height:1.4">Right: the ${c.grid} × ${c.grid} patch tokens, coloured by their 3 main directions (real features).</div></div>
    <div class="card-d"><div class="k">tile vector · ${c.dim} numbers</div><canvas class="bc"></canvas></div>
    <div class="card-d"><div class="k">this tile scored on its own</div><div id="iBars"></div>
      <div style="font-size:11px;color:var(--mustard-3);margin-top:6px;line-height:1.4">Illustrative only — the page decision uses the pooled vector of all tiles.</div></div>`;
  const tImg = $("img.t", insp), pImg = $("img.pmap", insp), cv = $("canvas", insp), ib = $("#iBars", insp);
  const per = Math.max(170, Math.min(520, 5200 / n));
  for (let k = 0; k < n; k++) {
    qs.forEach((q, j) => q.classList.toggle("hot", j === k));
    if (k > 0) qs[k - 1].classList.add("done");
    queue.scrollTop = Math.max(0, qs[k].offsetTop - queue.offsetTop - 60);
    $("#iTitle").textContent = `tile ${k + 1} of ${n} — what DINOv2 sees`;
    tImg.src = t.tiles[k]; pImg.src = c.maps[k];
    barcode(cv, q8(c.tile_vecs[k]));
    ib.innerHTML = bars3(c.tile_probs[k]); setBarsNow(ib);
    await A(pImg, [{ opacity: .2, transform: "scale(.92)" }, { opacity: 1, transform: "none" }], { duration: per * .6 }, g);
    await sleep(per * .4, g);
  }
  qs.forEach(q => { q.classList.remove("hot"); q.classList.add("done"); });

  setCap(pageTag(p), "Pooling the page into <em>one vector</em>", "L2-normalise every tile, average them, normalise again — each tile gets an equal vote.");
  insp.innerHTML = `<div class="card-d"><div class="k">${n} tile vectors → 1 page vector</div><canvas class="bc" id="pv"></canvas>
      <div style="font-size:11.5px;color:var(--mustard-3);margin-top:6px">L2 → mean → L2 · ${c.dim} numbers</div></div>
    <div class="card-d" style="opacity:0" id="pcaCard"><div class="k">PCA → ${c.n_components} numbers</div><canvas class="pc"></canvas>
      <div style="font-size:11.5px;color:var(--mustard-3);margin-top:6px">fitted on training manuscripts only, then frozen</div></div>
    <div class="card-d" style="opacity:0" id="svmCard"><div class="k">RBF-SVM → probabilities</div><div id="pBars">${bars3(c.probs)}</div>
      <div style="font-size:11.5px;color:var(--mustard-3);margin-top:6px;line-height:1.4">decision scores ${c.decision.map((v, i) => CLASSES[i] + " " + v.toFixed(2)).join(" · ")}</div></div>`;
  barcode($("#pv"), q8(c.page_vec));
  await A($("#pv"), [{ opacity: 0, transform: "scaleY(.2)" }, { opacity: 1, transform: "none" }], { duration: 700 }, g);
  await sleep(500, g);
  setCap(pageTag(p), "Compressing with <em>PCA</em>", `${c.dim} numbers become the ${c.n_components} directions the classifier was trained on.`);
  await A($("#pcaCard"), [{ opacity: 0 }, { opacity: 1 }], { duration: 300 }, g);
  await pcaChart($("#pcaCard canvas"), c.pca, g, 1000);
  await sleep(400, g);
  setCap(pageTag(p), "The saved SVM <em>decides</em>", "The RBF-kernel SVM (C = 10, γ = 0.1) gives a probability for each class.");
  await A($("#svmCard"), [{ opacity: 0 }, { opacity: 1 }], { duration: 300 }, g);
  await fillBars($("#pBars"), g, 900);
  $$(".out", svg).forEach(o => o.classList.toggle("win", +o.dataset.i === c.pred_idx));
  setCap(pageTag(p), `This page reads as <em>${c.pred}</em>`, `${pct(c.probs[c.pred_idx])} for ${c.pred}. Next: the page result.`);
}

/* ================================================================ 7 page result */
function vchart(probs, title, sub) {
  const k = argmax(probs);
  return `<div class="vchart"><h4>${title}</h4><p class="sub">${sub}</p><div class="vbars">${CLASSES.map((c, i) =>
    `<div class="vb ${i === k ? "win" : ""}"><span class="pct">${pct(probs[i], 0)}</span><div class="trk"><div class="fill" data-h="${probs[i]}"></div>${i === k ? `<div class="knob" data-h="${probs[i]}">★</div>` : ""}</div><span class="nm">${c}</span></div>`).join("")}</div></div>`;
}
async function growV(root, g, ms = 900) {
  await Promise.all([
    ...$$(".fill", root).map(f => A(f, [{ height: "0%" }, { height: (parseFloat(f.dataset.h) * 100) + "%" }], { duration: ms }, g)),
    ...$$(".knob", root).map(f => A(f, [{ bottom: "0%", opacity: 0 }, { bottom: (parseFloat(f.dataset.h) * 100) + "%", opacity: 1 }], { duration: ms }, g)),
  ]);
}
async function rPage(p, g) {
  const rec = p.ev.received, d = p.ev.detection, cr = p.ev.crop, t = p.ev.tiling, c = p.ev.classify;
  setCap(pageTag(p), `Page ${p.i + 1}: <em>${c.pred}</em>`, "Page-level prediction — one vote towards the manuscript's verdict.");
  const w = el(`<div class="page-res">
    <div class="imgs">
      <div style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.6fr);gap:14px;align-items:start">
        <div><p class="label-row"><span>Original</span><span>${rec.w} × ${rec.h}</span></p>${frameHTML(rec.image, rec.w, rec.h)}</div>
        <div><p class="label-row"><span>Leaf</span><span>${cr.w} × ${cr.h}</span></p><div class="cropbox"><img src="${cr.crop}" alt="" style="opacity:1"></div>
          <p class="label-row" style="margin-top:12px"><span>${t.kept_idx.length} tiles · click one</span><span>${c.ms_total} ms total</span></p><div class="tiles-out" style="margin-top:0;grid-template-columns:repeat(auto-fill,minmax(46px,1fr));gap:5px"></div></div>
      </div>
    </div>
    <div><div class="verdict-mini"><div class="k">page ${p.i + 1} · page-level prediction</div><div class="big">${c.pred}</div><div>${pct(c.probs[c.pred_idx])} confidence</div></div>
      ${vchart(c.probs, "Class probabilities", "this page only")}</div></div>`);
  $("#stage").appendChild(w);
  if (!d.skipped) boxSVG($("svg", w), rec.w, rec.h, d.box, { dim: 1, drawn: true });
  const out = $(".tiles-out", w);
  t.tiles.forEach((src, k) => { const b = el(`<button class="tthumb"><img alt=""></button>`); $("img", b).src = src; b.onclick = e => showTile(p, k, e.currentTarget); out.appendChild(b); });
  await A($(".imgs", w), [{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], { duration: 450 }, g);
  await A($(".verdict-mini", w), [{ opacity: 0, transform: "scale(.9)" }, { opacity: 1, transform: "none" }], { duration: 450 }, g);
  await growV(w, g);
}

/* ================================================================ errors */
async function rError(p, g) {
  const e = p.error, rec = p.ev.received, n = p.i + 1;
  const title = { corrupt: `Page ${n} could not be read — skipped.`, small: `Page ${n} is too small — skipped.`,
                  noleaf: `No palm leaf found on page ${n} — skipped.`, blank: `Page ${n} has no written tiles — skipped.`,
                  model: `The model failed on page ${n} — skipped.` }[e.code] || `Page ${n} skipped.`;
  setCap(pageTag(p), "This page was <em>skipped</em>", "One bad page never stops the others — processing continues.");
  const card = `<div class="err-card"><h4>${esc(title)}</h4><p>${esc(e.message)}</p><p class="muted small" style="margin-top:10px">${esc(p.name)}${e.cover != null ? ` · leaf-coloured pixels: ${pct(e.cover)} (shown in gold)` : ""}</p></div>`;
  const w = rec
    ? el(`<div class="split"><div>${frameHTML(rec.image, rec.w, rec.h, e.mask ? `<img class="mask" src="${e.mask}" alt="" style="opacity:.75">` : "")}</div>${card}</div>`)
    : el(`<div style="display:grid;place-items:center;min-height:380px">${card}</div>`);
  $("#stage").appendChild(w);
  await A(w, [{ opacity: 0 }, { opacity: 1 }], { duration: 500 }, g);
}

/* ================================================================ 8 results */
function summary() {
  const ok = st.pages.filter(p => p.ev.classify && !p.error);
  const mean = [0, 0, 0];
  ok.forEach(p => p.ev.classify.probs.forEach((v, i) => { mean[i] += v / ok.length; }));
  const k = argmax(mean);
  return { ok, mean, k, pred: CLASSES[k], skipped: st.pages.length - ok.length,
           agree: ok.filter(p => p.ev.classify.pred_idx === k).length,
           tiles: ok.reduce((a, p) => a + p.ev.tiling.kept_idx.length, 0) };
}
async function rResults(g) {
  const S = summary();
  if (!S.ok.length) {
    setCap("All pages", "No page could be <em>classified</em>", "Every page was skipped — see the reasons below.");
    $("#stage").appendChild(el(`<div class="err-card" style="max-width:none"><h4>Nothing to classify</h4>${st.pages.map(p => `<p><b>Page ${p.i + 1}</b> (${esc(p.name)}): ${esc(p.error ? p.error.message : "not processed")}</p>`).join("")}</div>`));
    return;
  }
  setCap("Manuscript", `The manuscript is <em>${S.pred}</em>`, "Manuscript-level prediction: the class with the highest MEAN probability across its pages — the same rule used to score the model.");
  const truth = st.truth ? (st.truth.label === S.pred
      ? `<div class="truth">Catalogue label for ${st.truth.id}: <b>${st.truth.label}</b> ✓ matches — this manuscript was held out from training.</div>`
      : `<div class="truth bad">Catalogue label for ${st.truth.id}: <b>${st.truth.label}</b> ✗ the model says ${S.pred}. An honest miss on a held-out manuscript.</div>`) : "";
  const w = el(`<div class="dash">
    <div class="hero-v">
      <div class="top-row"><div class="cls-ico">${ICON[S.pred]}</div><div><div class="k">manuscript-level prediction</div><div class="name">${S.pred}</div>
        <div class="conf">mean probability <span id="rConf">0</span>%</div></div></div>
      <div class="stats">
        <div class="stat"><div class="n" id="rOk">0</div><div class="l">pages processed</div></div>
        <div class="stat"><div class="n" id="rSkip">0</div><div class="l">pages skipped</div></div>
        <div class="stat"><div class="n"><span id="rAgree">0</span>/${S.ok.length}</div><div class="l">pages agree</div></div>
        <div class="stat"><div class="n" id="rTiles">0</div><div class="l">tiles read</div></div>
      </div>
      ${truth}
      <div class="agg">Pages are combined by averaging their three probabilities — not by majority vote — exactly as in the project's evaluation. The model only knows Tantra, astrology and literature; a manuscript on any other subject is still forced into one of them.</div>
    </div>
    ${vchart(S.mean, "Average confidence", `mean over ${S.ok.length} page${S.ok.length > 1 ? "s" : ""}`)}
    <div class="stackchart"><h4>Page-by-page breakdown</h4><p class="muted small" style="margin:0">each column is one page; click it for every detail</p>
      <div class="cols">${st.pages.map(p => p.ev.classify && !p.error
        ? `<div class="col" data-i="${p.i}" title="Page ${p.i + 1}: ${p.ev.classify.pred}">${p.ev.classify.probs.map((v, i) => `<div style="height:${v * 100}%;background:${CCOL[CLASSES[i]]}"></div>`).join("")}</div>`
        : `<div class="col" data-i="${p.i}" title="Page ${p.i + 1}: skipped" style="background:repeating-linear-gradient(45deg,#EAD6BE 0 6px,#F7F4EF 6px 12px)"></div>`).join("")}</div>
      <div class="legend">${CLASSES.map(c => `<span><i style="background:${CCOL[c]}"></i>${c}</span>`).join("")}<span><i style="background:#EAD6BE"></i>skipped</span></div></div>
    <div class="stackchart"><h4>Pages</h4><div class="pcards">${st.pages.map(p => {
      if (!p.ev.classify || p.error) return `<div class="pcard err"><div class="row"><span>Page ${p.i + 1}</span><span class="chip" style="background:var(--paper)">skipped</span></div><div class="small">${esc(p.error ? p.error.message : "")}</div></div>`;
      const c = p.ev.classify;
      return `<button class="pcard" data-i="${p.i}"><img class="strip" src="${p.ev.crop.crop}" alt=""><div class="row"><span>Page ${p.i + 1}</span><span class="chip c-${c.pred}">${c.pred} ${pct(c.probs[c.pred_idx], 0)}</span></div>
        <div class="stack">${c.probs.map((v, i) => `<div style="width:${v * 100}%;background:${CCOL[CLASSES[i]]}"></div>`).join("")}</div></button>`;
    }).join("")}</div></div>
    <div class="dash-actions"><button class="pill pill-gold" id="dReplay">Replay the journey</button><button class="pill pill-ghost" style="color:var(--paper);box-shadow:inset 0 0 0 1.5px rgba(247,244,239,.4)" id="dNew">New upload</button></div>
  </div>`);
  $("#stage").appendChild(w);
  $$(".pcard[data-i], .col", w).forEach(b => b.onclick = () => { const p = st.pages[+b.dataset.i]; if (p.ev.classify && !p.error) openPage(p); });
  $("#dReplay", w).onclick = () => { st.playing = true; goTo(0); };
  $("#dNew", w).onclick = newUpload;
  const cols = $$(".col", w);
  await A($(".hero-v", w), [{ opacity: 0, transform: "translateY(16px) scale(.98)" }, { opacity: 1, transform: "none" }], { duration: 600 }, g);
  await Promise.all([
    countUp($("#rConf"), S.mean[S.k] * 100, 1200, g, v => v.toFixed(1)),
    countUp($("#rOk"), S.ok.length, 900, g), countUp($("#rSkip"), S.skipped, 900, g),
    countUp($("#rAgree"), S.agree, 900, g), countUp($("#rTiles"), S.tiles, 1200, g),
    growV(w, g, 1100),
    ...cols.map((c, i) => sleep(70 * i, g).then(() => A(c, [{ height: "0%" }, { height: "100%" }], { duration: 700 }, g))),
    ...$$(".pcard", w).map((c, i) => sleep(60 * i, g).then(() => A(c, [{ opacity: 0, transform: "translateY(12px)" }, { opacity: 1, transform: "none" }], { duration: 450 }, g))),
  ]);
}

/* ================================================================ details */
function openPage(p) {
  const rec = p.ev.received, d = p.ev.detection, cr = p.ev.crop, t = p.ev.tiling, c = p.ev.classify;
  const body = $("#modalBody");
  body.innerHTML = `<p class="eyebrow">page ${p.i + 1} of ${st.pages.length} · page-level result</p><h3>${c.pred} <span style="font-size:20px;color:var(--muted)">${pct(c.probs[c.pred_idx])}</span></h3>
    <p class="muted small" style="margin:0">${esc(p.name)} · ${rec.w} × ${rec.h} px · processed in ${c.ms_total} ms</p>
    <div class="mgrid"><div>
      <div class="msec">original photograph ${d.skipped ? "(detection skipped)" : "· detected leaf"}</div>${frameHTML(rec.image, rec.w, rec.h)}
      <div class="msec">cropped leaf · ${cr.w} × ${cr.h} px</div><img src="${cr.crop}" alt="" style="width:100%;border-radius:14px">
      <div class="msec">${t.kept_idx.length} tiles (side ${t.side} px, stride ${t.stride} px) — click a tile</div><div class="mtiles"></div>
    </div><div>
      <div class="msec">page probabilities</div>${bars3(c.probs, true)}
      <div class="msec">PCA · ${c.n_components} numbers</div><canvas class="pc" style="background:var(--paper-2);border-radius:12px"></canvas>
      <div class="msec">SVM decision scores</div><p class="small" style="margin:0">${c.decision.map((v, i) => `${CLASSES[i]} <b>${v.toFixed(2)}</b>`).join(" · ")}</p>
      ${d.skipped ? "" : `<div class="msec">detection</div><p class="small" style="margin:0">hue purity <b>${d.info.purity.toFixed(2)}</b> · aspect <b>${d.info.ar.toFixed(2)} : 1</b> · ${d.info.n_bands} candidate(s) · ${d.ms} ms</p>`}
      <div class="msec">model</div><p class="small" style="margin:0">DINOv2 ViT-B/14 (frozen) on ${t.kept_idx.length} tiles: <b>${c.ms_model} ms</b>; CLS + patch mean = ${c.dim} numbers per tile; pooled L2 → mean → L2.</p>
    </div></div>`;
  if (!d.skipped) boxSVG($("svg", body), rec.w, rec.h, d.box, { dim: 1, drawn: true });
  setBarsNow(body);
  pcaChart($("canvas.pc", body), c.pca, null, 0, true);
  const mt = $(".mtiles", body);
  t.tiles.forEach((src, k) => { const b = el(`<button class="tthumb"><img alt=""><span class="i">${k + 1}</span></button>`); $("img", b).src = src; b.onclick = e => showTile(p, k, e.currentTarget); mt.appendChild(b); });
  $("#modal").classList.remove("hidden");
}
function showTile(p, k, anchor) {
  const t = p.ev.tiling, c = p.ev.classify, pop = $("#pop");
  const std = t.stds[t.kept_idx[k]];
  pop.innerHTML = `<div class="k">tile ${k + 1} of ${t.kept_idx.length} · page ${p.i + 1}</div>
    <div class="pmap-row"><img class="t" src="${t.tiles[k]}" alt="">${c ? `<img class="pmap" src="${c.maps[k]}" alt="">` : ""}</div>
    <div class="k">pixel std ${std} · side ${t.side} px</div>
    ${c ? `<div class="k">this tile scored on its own</div>${bars3(c.tile_probs[k])}<div class="note">Illustrative: the page prediction uses the pooled vector of all ${t.kept_idx.length} tiles, not tile votes.</div>`
        : `<div class="note">The model has not reached this tile yet.</div>`}`;
  setBarsNow(pop);
  pop.classList.remove("hidden");
  const r = anchor.getBoundingClientRect(), pw = 280, ph = pop.offsetHeight;
  let x = r.right + 10, y = r.top;
  if (x + pw > innerWidth - 10) x = r.left - pw - 10;
  if (x < 10) x = 10;
  if (y + ph > innerHeight - 10) y = innerHeight - ph - 10;
  pop.style.left = x + "px"; pop.style.top = Math.max(10, y) + "px";
}

function newUpload() {
  cancelAll();
  st.runId++;
  st.playing = false; st.paused = false;
  $("#stage").innerHTML = "";
  hideWaiting();
  $("#theatre").classList.add("hidden");
  $("#upload").classList.remove("hidden");
  renderFiles();
}

/* ================================================================ wiring */
function wire() {
  const drop = $("#drop"), input = $("#fileInput");
  input.onchange = () => { addFiles([...input.files]); input.value = ""; };
  ["dragenter", "dragover"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach(e => drop.addEventListener(e, ev => { ev.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", ev => addFiles([...ev.dataTransfer.files]));
  drop.addEventListener("keydown", ev => { if (ev.key === "Enter" || ev.key === " ") { ev.preventDefault(); input.click(); } });
  $("#clearBtn").onclick = () => { st.files.forEach(f => URL.revokeObjectURL(f.url)); st.files = []; st.truth = null; renderFiles(); };
  $("#startBtn").onclick = start;

  $("#playBtn").onclick = () => {
    if (st.finished) { st.playing = true; goTo(0); return; }
    setPlaying(!st.playing);
  };
  $("#nextBtn").onclick = () => { const n = nextIdx(st.cur, 1); if (n !== st.cur) goTo(n); };
  $("#prevBtn").onclick = () => { const n = nextIdx(st.cur, -1); if (n !== st.cur) goTo(n); };
  $("#replayBtn").onclick = () => goTo(st.cur);
  $("#restartBtn").onclick = () => { st.playing = true; goTo(0); };
  $("#skipBtn").onclick = () => goTo(st.steps.length - 1);
  $("#newBtn").onclick = newUpload;
  $$("#speed button").forEach(b => b.onclick = () => {
    st.speed = +b.dataset.s;
    $$("#speed button").forEach(x => x.classList.toggle("on", x === b));
    st.anims.forEach(a => { a.playbackRate = st.speed; });
  });
  $$("#timeline li").forEach(li => li.onclick = () => {
    const want = +li.dataset.i, cur = st.steps[st.cur];
    const page = cur && cur.page != null ? cur.page : 0;
    const k = st.steps.findIndex(s => PILL[s.kind] === want && (s.page == null || s.page === page) && stepState(s) !== "skip");
    if (k >= 0) goTo(k);
  });
  $("#modal").onclick = e => { if (e.target.id === "modal" || e.target.classList.contains("modal-x")) $("#modal").classList.add("hidden"); };
  document.addEventListener("click", e => { if (!e.target.closest(".tthumb") && !e.target.closest("#pop")) $("#pop").classList.add("hidden"); });
  document.addEventListener("keydown", e => {
    if (e.key === "Escape") { $("#modal").classList.add("hidden"); $("#pop").classList.add("hidden"); }
    if ($("#theatre").classList.contains("hidden") || e.target.closest("input")) return;
    if (e.key === " ") { e.preventDefault(); $("#playBtn").click(); }
    if (e.key === "ArrowRight") $("#nextBtn").click();
    if (e.key === "ArrowLeft") $("#prevBtn").click();
  });
}

wire();
pollStatus();
