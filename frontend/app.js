"use strict";

// styles hide the results only once script is running (they stay visible without it)
document.documentElement.classList.add("js");

const $ = (id) => document.getElementById(id);
const els = {
  strip: $("strip"), uploadCard: $("upload-card"), file: $("file"),
  paper: $("paper"), img: $("line-img"), canvas: $("attn"),
  output: $("output"), outText: $("out-text"),
  results: $("results"), gtRuns: $("gt-runs"), hypRuns: $("hyp-runs"),
  gtWrap: $("gt-input-wrap"), gtInput: $("gt-input"),
  cerOurs: $("cer-ours"), metaOurs: $("meta-ours"),
  cerTess: $("cer-tess"), tessRuns: $("tess-runs"),
  verdict: $("verdict"), pillDevice: $("pill-device"),
};

let presets = [];
let current = null;      // last /api/recognize response
let runToken = 0;        // cancels stale animations
let animFrame = 0;

// ------------------------------------------------------------------ boot
async function boot() {
  try {
    const [info, list] = await Promise.all([
      fetch("/api/info").then((r) => r.json()),
      fetch("/api/presets").then((r) => r.json()),
    ]);
    presets = list;
    const dev = { cpu: "CPU", mps: "Apple GPU (MPS)", cuda: "NVIDIA GPU" }[info.device.split(":")[0]] || info.device;
    els.pillDevice.textContent = "Ready to read";
    els.pillDevice.title = `Model running on ${dev}`;
    els.pillDevice.classList.add("live");
    renderStrip();
  } catch (e) {
    els.pillDevice.textContent = "Can't reach the AI right now";
  }
}

function renderStrip() {
  presets.forEach((p, i) => {
    const c = document.createElement("button");
    c.className = "card";
    c.dataset.id = p.id;
    c.title = `Sample ${i + 1}`;
    c.innerHTML = `<span class="key">${i + 1}</span><img src="${p.file}" alt="sample ${i + 1}">`;
    c.addEventListener("click", () => runPreset(p.id));
    els.strip.insertBefore(c, els.uploadCard);
  });
}

function setActive(id) {
  document.querySelectorAll(".card").forEach((c) => c.classList.toggle("active", c.dataset.id === id));
}

// ------------------------------------------------------------------ run
function resetView(keepImage = false) {
  runToken++;
  cancelAnimationFrame(animFrame);
  els.results.classList.remove("show");
  els.verdict.classList.remove("show");
  els.output.classList.remove("typing");
  els.paper.classList.remove("sweeping");
  els.outText.textContent = "";
  clearCanvas();
  if (!keepImage) {
    els.paper.classList.add("idle");
    els.img.removeAttribute("src");
    current = null;
    setActive(null);
    els.gtWrap.classList.remove("show");
  }
}

function loadImage(src) {
  return new Promise((res, rej) => {
    els.img.onload = () => res();
    els.img.onerror = rej;
    els.img.src = src;
  });
}

async function runPreset(id) {
  resetView(true);
  const token = runToken;
  const p = presets.find((x) => x.id === id);
  setActive(id);
  els.gtWrap.classList.remove("show");
  els.paper.classList.remove("idle");
  await loadImage(p.file);
  els.paper.classList.add("busy");
  try {
    const r = await fetch(`/api/recognize/preset/${id}`, { method: "POST" });
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();
    if (token !== runToken) return;
    els.paper.classList.remove("busy");
    current = data;
    play(data, token);
  } catch (e) {
    els.paper.classList.remove("busy");
    console.error(e);
    toast("Sorry, something went wrong reading that image. Please try another one.");
  }
}

async function runUpload(file) {
  if (!file || !file.type.startsWith("image/")) return toast("Please choose a photo (an image file).");
  resetView(true);
  const token = runToken;
  setActive(null);
  els.paper.classList.remove("idle");
  await loadImage(URL.createObjectURL(file));
  els.paper.classList.add("busy");
  const fd = new FormData();
  fd.append("file", file);
  fd.append("gt", els.gtInput.value || "");
  try {
    const r = await fetch("/api/recognize", { method: "POST", body: fd });
    if (!r.ok) throw new Error(await r.text());
    const data = await r.json();
    if (token !== runToken) return;
    await loadImage(data.image); // show what the model actually saw (cleaned crop)
    els.paper.classList.remove("busy");
    current = data;
    els.gtInput.value = "";
    els.gtWrap.classList.add("show");
    play(data, token);
  } catch (e) {
    els.paper.classList.remove("busy");
    console.error(e);
    toast("Sorry, something went wrong reading that image. Please try another one.");
  }
}

// ------------------------------------------------------------------ attention sweep
function sizeCanvas() {
  const dpr = window.devicePixelRatio || 1;
  const w = els.img.clientWidth, h = els.img.clientHeight;
  els.canvas.width = Math.max(1, Math.round(w * dpr));
  els.canvas.height = Math.max(1, Math.round(h * dpr));
  return { ctx: els.canvas.getContext("2d"), W: els.canvas.width, H: els.canvas.height };
}

function clearCanvas() {
  const ctx = els.canvas.getContext("2d");
  ctx.clearRect(0, 0, els.canvas.width, els.canvas.height);
  els.canvas.style.opacity = 1;
  els.canvas.style.transition = "";
}

// glow colours come from the stylesheet's tokens (the teal and its pale tint),
// resolved to rgb through a 1px canvas so any CSS colour syntax works
function tokenColour(name, fallback) {
  const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true });
  c.fillStyle = fallback;
  c.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  c.fillRect(0, 0, 1, 1);
  const d = c.getImageData(0, 0, 1, 1).data;
  return `rgb(${d[0]}, ${d[1]}, ${d[2]})`;
}
let glow = null;

function drawAttention(ctx, W, H, attn, trail) {
  if (!glow) glow = { focus: tokenColour("--color-accent", "rgb(0, 120, 115)"), trail: tokenColour("--color-accent-soft", "rgb(200, 235, 232)") };
  ctx.clearRect(0, 0, W, H);
  const n = attn.length, bw = W / n;
  // where the model has already read: the pale tint
  ctx.fillStyle = glow.trail;
  for (let i = 0; i < n; i++) {
    const t = trail[i];
    if (t > 0.02) {
      ctx.globalAlpha = Math.min(0.6, t * 0.6);
      ctx.fillRect(i * bw, 0, bw + 1, H);
    }
  }
  // where it is looking now: the teal
  ctx.fillStyle = glow.focus;
  for (let i = 0; i < n; i++) {
    const a = Math.pow(attn[i], 1.4);
    if (a > 0.02) {
      ctx.globalAlpha = Math.min(0.9, a * 0.9);
      ctx.fillRect(i * bw, 0, bw + 1, H);
    }
  }
  ctx.globalAlpha = 1;
}

function play(data, token) {
  const steps = data.steps || [];
  els.output.classList.add("typing");
  if (!steps.length) { // no attention (e.g. cached fallback without steps)
    els.outText.textContent = data.text;
    return finish(data, token);
  }
  const { ctx, W, H } = sizeCanvas();
  els.paper.classList.add("sweeping");
  const n = steps.length;
  const D = Math.min(3400, Math.max(1800, n * 85));
  const trail = new Float32Array(steps[0].attn.length);
  const t0 = performance.now();
  let lastShown = -1;

  const frame = (now) => {
    if (token !== runToken) return;
    // rAF timestamps can be slightly earlier than t0, so clamp at 0 (else steps[-1] crashes the sweep)
    const s = Math.max(0, Math.min(n - 1e-6, ((now - t0) / D) * n));
    const k = Math.floor(s), f = s - k;
    const a = steps[k].attn, b = steps[Math.min(n - 1, k + 1)].attn;
    const cur = a.map((v, i) => v * (1 - f) + b[i] * f);
    for (let i = 0; i < trail.length; i++) trail[i] = Math.max(trail[i] * 0.995, cur[i] * 0.6);
    drawAttention(ctx, W, H, cur, trail);
    if (k !== lastShown) {
      els.outText.textContent = steps[k].text;
      lastShown = k;
    }
    if (now - t0 < D) {
      animFrame = requestAnimationFrame(frame);
    } else {
      els.outText.textContent = data.text;
      els.canvas.style.transition = "opacity .7s ease";
      els.canvas.style.opacity = 0;
      els.paper.classList.remove("sweeping");
      finish(data, token);
    }
  };
  animFrame = requestAnimationFrame(frame);
}

// ------------------------------------------------------------------ results
function runsHTML(runs) {
  return (runs || []).map((r) => `<span class="${r.kind}">${escapeHTML(r.text)}</span>`).join("");
}
function escapeHTML(s) {
  return s.replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
}
const pct = (x) => (x * 100).toFixed(1).replace(/\.0$/, "") + "%";
// the audience sees accuracy (share of letters read correctly) = 1 - character error rate
const acc = (c) => Math.max(0, 1 - c.cer);

function countUp(el, target, delay = 0, dur = 900) {
  const token = runToken;
  setTimeout(() => {
    const t0 = performance.now();
    const step = (now) => {
      if (token !== runToken) return;
      const p = Math.min(1, (now - t0) / dur);
      el.textContent = pct(target * (1 - Math.pow(1 - p, 3)));
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }, delay);
}

function finish(data, token, animate = true) {
  if (token !== runToken) return;
  setTimeout(() => els.output.classList.remove("typing"), 400);
  const cmp = data.compare, base = data.baseline || {};

  // diff card
  if (cmp) {
    els.gtRuns.innerHTML = runsHTML(cmp.ref_runs);
    els.hypRuns.innerHTML = runsHTML(cmp.hyp_runs);
  } else {
    els.gtRuns.innerHTML = `<span class="unknown">Type the words above to check the AI's reading</span>`;
    els.hypRuns.textContent = data.text;
  }

  // our score
  const secs = `read in ${(data.latency_ms / 1000).toFixed(1)} seconds`;
  els.metaOurs.innerHTML = cmp
    ? `${cmp.errors === 0 ? "No" : cmp.errors} mistake${cmp.errors === 1 ? "" : "s"} in ${cmp.ref_len} letters<br>${secs}`
    : secs;
  if (cmp) animate ? countUp(els.cerOurs, acc(cmp), 250) : (els.cerOurs.textContent = pct(acc(cmp)));
  else els.cerOurs.textContent = "";

  // tesseract
  els.tessRuns.classList.toggle("empty", !base.available);
  if (!base.available) {
    els.tessRuns.textContent = "Not set up on this computer";
    els.cerTess.textContent = "";
  } else {
    els.tessRuns.innerHTML = base.compare ? runsHTML(base.compare.hyp_runs) : escapeHTML(base.text || "");
    if (!base.text) els.tessRuns.innerHTML = `<span class="bad">(couldn't find any text)</span>`;
    if (base.compare) animate ? countUp(els.cerTess, acc(base.compare), 900, 1100) : (els.cerTess.textContent = pct(acc(base.compare)));
    else els.cerTess.textContent = "";
  }

  // verdict
  els.verdict.innerHTML = verdictHTML(cmp, base.compare);
  els.results.classList.add("show");
  els.verdict.classList.toggle("instant", !animate);
  if (els.verdict.innerHTML) els.verdict.classList.add("show");
  else els.verdict.classList.remove("show");
}

function verdictHTML(ours, theirs) {
  if (!ours || !theirs) return "";
  if (ours.errors === 0)
    return `<span class="g">Every letter read correctly.</span> Ordinary software got <span class="r">${theirs.errors} letters wrong</span> on the same line.`;
  if (theirs.errors > ours.errors) {
    const x = theirs.errors / ours.errors;
    return `<span class="g">${x >= 10 ? Math.round(x) : x.toFixed(1).replace(/\.0$/, "")} times fewer mistakes</span> than ordinary software.`;
  }
  return "";
}

// live scoring of uploads once the presenter types the ground truth
let cmpTimer = 0;
els.gtInput.addEventListener("input", () => {
  clearTimeout(cmpTimer);
  cmpTimer = setTimeout(async () => {
    if (!current) return;
    const ref = els.gtInput.value;
    const r = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ ref, hyp: current.text, tess: current.baseline ? current.baseline.text : null }),
    }).then((x) => x.json());
    current.gt = ref;
    current.compare = r.compare;
    if (current.baseline) current.baseline.compare = r.baseline;
    finish(current, runToken, false);
  }, 250);
});

// ------------------------------------------------------------------ input
// the upload card is a label; let the keyboard open it too
els.uploadCard.addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") { e.preventDefault(); e.stopPropagation(); els.file.click(); }
});
els.file.addEventListener("change", () => { runUpload(els.file.files[0]); els.file.value = ""; });

["dragenter", "dragover"].forEach((ev) => window.addEventListener(ev, (e) => {
  e.preventDefault();
  els.uploadCard.classList.add("drag");
}));
["dragleave", "drop"].forEach((ev) => window.addEventListener(ev, (e) => {
  e.preventDefault();
  if (ev === "dragleave" && e.relatedTarget) return;
  els.uploadCard.classList.remove("drag");
  if (ev === "drop") runUpload(e.dataTransfer.files[0]);
}));
window.addEventListener("paste", (e) => {
  const item = [...(e.clipboardData?.items || [])].find((i) => i.type.startsWith("image/"));
  if (item) runUpload(item.getAsFile());
});

window.addEventListener("keydown", (e) => {
  if (e.target.tagName === "INPUT") return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const n = parseInt(e.key, 10);
  if (n >= 1 && n <= presets.length) return runPreset(presets[n - 1].id);
  const k = e.key.toLowerCase();
  if (e.key === "?") $("keys").classList.toggle("show");
  else if (k === "u") els.file.click();
  else if (k === "r") resetView(false);
  else if (k === "f") document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen();
  else if (e.key === " " && current) {
    e.preventDefault();
    const data = current;
    resetView(true);
    current = data;
    play(data, runToken);
  }
});

window.addEventListener("resize", () => { if (current) { const { ctx, W, H } = sizeCanvas(); ctx.clearRect(0, 0, W, H); } });

function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast";
  t.textContent = msg;
  document.body.appendChild(t);
  setTimeout(() => t.remove(), 4000);
}

boot();
