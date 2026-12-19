import * as ort from "./vendor/ort.wasm.min.mjs";
import { MODEL_SIZE, toTensorData, computeAlpha, composite, alphaBounds } from "./core.js";

const MAX_SIDE = 4096;          // sisi terpanjang maksimum yang diproses
const $ = (id) => document.getElementById(id);
const fileInput = $("fileInput"), uploadArea = $("uploadArea");
const removeBtn = $("removeBtn"), downloadBtn = $("downloadBtn"), resetBtn = $("resetBtn");
const originalPreview = $("originalPreview"), resultPreview = $("resultPreview");
const statusEl = $("status"), bar = $("bar"), barFill = $("barFill");
const bgColor = $("bgColor"), cropChk = $("cropChk");

// ---- ONNX Runtime Web: semua berkas dihosting sendiri (tanpa CDN) ----
ort.env.wasm.wasmPaths = new URL("./vendor/", import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated
  ? Math.max(1, Math.min(4, navigator.hardwareConcurrency || 2)) : 1;
ort.env.wasm.proxy = true;       // inferensi di worker supaya halaman tidak membeku

let origCanvas = null, origName = "gambar", resultCanvas = null, resultBounds = null;
let bg = "transparent", busy = false, sessionPromise = null, runToken = 0;

const setStatus = (t, err = false) => { statusEl.textContent = t || ""; statusEl.classList.toggle("err", !!err); };
function setProgress(p) {
  bar.style.visibility = p == null ? "hidden" : "visible";
  if (p != null) barFill.style.width = Math.max(0, Math.min(100, p)) + "%";
}
const frame = () => new Promise((r) => requestAnimationFrame(() => setTimeout(r, 0)));
const mb = (n) => (n / 1048576).toFixed(0);

// ---------- Pemuatan model (potongan kecil, di-cache di browser, diverifikasi SHA-256) ----------
async function readWithProgress(res, expected, onBytes) {
  const buf = new Uint8Array(expected);
  if (!res.body) {
    const ab = new Uint8Array(await res.arrayBuffer());
    if (ab.length !== expected) throw new Error("Ukuran berkas model tidak sesuai.");
    buf.set(ab); onBytes(ab.length); return buf;
  }
  const reader = res.body.getReader();
  let n = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (n + value.length > expected) throw new Error("Ukuran berkas model tidak sesuai.");
    buf.set(value, n); n += value.length; onBytes(value.length);
  }
  if (n !== expected) throw new Error("Unduhan model terputus. Coba lagi.");
  return buf;
}

async function sha256Hex(bytes) {
  if (!(self.crypto && crypto.subtle)) return null;
  const d = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(d, (b) => b.toString(16).padStart(2, "0")).join("");
}

async function fetchModelBytes() {
  const base = new URL("./model/", import.meta.url);
  const mres = await fetch(new URL("manifest.json", base), { cache: "no-cache" });
  if (!mres.ok) throw new Error("Berkas model tidak ditemukan (" + mres.status + ").");
  const man = await mres.json();
  const cacheName = "removebg-model-" + man.sha256.slice(0, 12);
  let cache = null;
  try {
    cache = await caches.open(cacheName);
    for (const k of await caches.keys()) if (k.startsWith("removebg-model-") && k !== cacheName) caches.delete(k);
  } catch (_) { cache = null; }

  const attempt = async (useCache) => {
    const bytes = new Uint8Array(man.totalBytes);
    let off = 0, loaded = 0, fromCache = true;
    const tick = () => {
      setProgress((loaded / man.totalBytes) * 100);
      setStatus(fromCache
        ? "Memuat model dari penyimpanan browser…"
        : "Mengunduh model (sekali saja, " + mb(man.totalBytes) + " MB)… " + Math.round((loaded / man.totalBytes) * 100) + "%");
    };
    for (const p of man.parts) {
      const url = new URL(p.file, base).href;
      let part = null;
      if (useCache && cache) {
        const hit = await cache.match(url);
        if (hit) { part = await readWithProgress(hit, p.bytes, (n) => { loaded += n; tick(); }); }
      }
      if (!part) {
        fromCache = false;
        const res = await fetch(url);
        if (!res.ok) throw new Error("Gagal mengunduh model (" + res.status + ").");
        part = await readWithProgress(res, p.bytes, (n) => { loaded += n; tick(); });
        if (cache) { try { await cache.put(url, new Response(part)); } catch (_) { /* kuota penuh: abaikan */ } }
      }
      bytes.set(part, off); off += part.length;
    }
    return bytes;
  };

  let bytes = await attempt(true);
  const h = await sha256Hex(bytes);
  if (h && h !== man.sha256) {
    if (cache) await caches.delete(cacheName);
    cache = null; try { cache = await caches.open(cacheName); } catch (_) {}
    bytes = await attempt(false);
    const h2 = await sha256Hex(bytes);
    if (h2 && h2 !== man.sha256) throw new Error("Berkas model rusak (checksum tidak cocok).");
  }
  return bytes;
}

function getSession() {
  if (!sessionPromise) {
    sessionPromise = (async () => {
      const bytes = await fetchModelBytes();
      setProgress(null); setStatus("Menyiapkan model…");
      await frame();
      return ort.InferenceSession.create(bytes, { executionProviders: ["wasm"], graphOptimizationLevel: "all" });
    })();
    sessionPromise.catch(() => { sessionPromise = null; });
  }
  return sessionPromise;
}

// ---------- Gambar ----------
function halveDownTo(canvas, tw, th) {
  // perkecil bertahap (maks 2x per langkah) agar tidak ada aliasing
  let c = canvas;
  while (c.width > tw * 2 || c.height > th * 2) {
    const n = document.createElement("canvas");
    n.width = Math.max(tw, Math.ceil(c.width / 2)); n.height = Math.max(th, Math.ceil(c.height / 2));
    const x = n.getContext("2d"); x.imageSmoothingQuality = "high"; x.drawImage(c, 0, 0, n.width, n.height);
    c = n;
  }
  const out = document.createElement("canvas"); out.width = tw; out.height = th;
  const ctx = out.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high"; ctx.drawImage(c, 0, 0, tw, th);
  return out;
}

async function decodeFile(file) {
  let bmp;
  if (window.createImageBitmap) {
    try { bmp = await createImageBitmap(file, { imageOrientation: "from-image" }); } catch (_) { bmp = null; }
  }
  if (!bmp) {
    const url = URL.createObjectURL(file);
    try {
      bmp = await new Promise((res, rej) => { const i = new Image(); i.onload = () => res(i); i.onerror = () => rej(new Error("x")); i.src = url; });
    } finally { URL.revokeObjectURL(url); }
  }
  const w0 = bmp.width || bmp.naturalWidth, h0 = bmp.height || bmp.naturalHeight;
  const s = Math.min(1, MAX_SIDE / Math.max(w0, h0));
  const c = document.createElement("canvas");
  c.width = Math.max(1, Math.round(w0 * s)); c.height = Math.max(1, Math.round(h0 * s));
  const ctx = c.getContext("2d", { willReadFrequently: true });
  ctx.imageSmoothingQuality = "high"; ctx.drawImage(bmp, 0, 0, c.width, c.height);
  if (bmp.close) bmp.close();
  return { canvas: c, shrunk: s < 1, w0, h0 };
}

function clearResult() {
  resultCanvas = null; resultBounds = null;
  resultPreview.innerHTML = '<div class="placeholder">Hasil foto tanpa background</div>';
  downloadBtn.disabled = true;
}

function applyPreviewBg() {
  resultPreview.classList.toggle("checker", bg === "transparent");
  resultPreview.style.background = bg === "transparent" ? "" : bg;
}

async function loadFile(file) {
  if (busy) return;
  if (!file || !/^image\//.test(file.type)) { setStatus("Pilih file gambar yang valid (JPG, PNG, atau WEBP).", true); return; }
  setStatus("Membuka gambar…"); setProgress(null);
  let dec;
  try { dec = await decodeFile(file); }
  catch (_) { setStatus("Gambar tidak dapat dibuka. Coba format JPG, PNG, atau WEBP.", true); return; }
  origCanvas = dec.canvas;
  origName = (file.name || "gambar").replace(/\.[^.]+$/, "") || "gambar";
  originalPreview.innerHTML = ""; originalPreview.appendChild(origCanvas);
  clearResult();
  removeBtn.disabled = false; resetBtn.disabled = false;
  setStatus(dec.shrunk ? "Gambar diperkecil ke maks. " + MAX_SIDE + " px agar muat di memori." : "");
  runRemoval();   // otomatis diproses
}

// ---------- Proses ----------
async function runRemoval() {
  if (!origCanvas || busy) return;
  busy = true; const token = ++runToken;
  removeBtn.disabled = true; resetBtn.disabled = true; downloadBtn.disabled = true;
  const t0 = performance.now();
  try {
    const session = await getSession();
    setProgress(null); setStatus("Memproses gambar…");
    await frame();
    const W = origCanvas.width, H = origCanvas.height;
    const src = origCanvas.getContext("2d").getImageData(0, 0, W, H).data;
    const small = halveDownTo(origCanvas, MODEL_SIZE, MODEL_SIZE);
    const input = toTensorData(small.getContext("2d").getImageData(0, 0, MODEL_SIZE, MODEL_SIZE).data);
    const out = await session.run({ input_image: new ort.Tensor("float32", input, [1, 3, MODEL_SIZE, MODEL_SIZE]) });
    const logits = out.output_image.data;
    setStatus("Menghaluskan tepi…"); await frame();
    const alpha = computeAlpha(logits, W, H);
    const rgba = composite(alpha, src, W, H);
    if (token !== runToken) return;
    const c = document.createElement("canvas"); c.width = W; c.height = H;
    c.getContext("2d").putImageData(new ImageData(rgba, W, H), 0, 0);
    resultCanvas = c; resultBounds = alphaBounds(rgba, W, H);
    resultPreview.innerHTML = ""; resultPreview.appendChild(c); applyPreviewBg();
    downloadBtn.disabled = false;
    setStatus("Selesai ✔ (" + ((performance.now() - t0) / 1000).toFixed(1) + " dtk)");
  } catch (err) {
    console.error(err);
    setProgress(null);
    const m = String((err && err.message) || err);
    const oom = /memory|alloc|abort|bad_alloc|RuntimeError/i.test(m);
    setStatus(oom
      ? "Memori perangkat tidak cukup untuk model ini. Tutup tab lain atau coba di komputer/HP dengan RAM lebih besar."
      : "Gagal memproses: " + m, true);
  } finally {
    setProgress(null);
    busy = false; removeBtn.disabled = !origCanvas; resetBtn.disabled = !origCanvas;
  }
}

// ---------- Unduh ----------
async function exportBlob() {
  const W = resultCanvas.width, H = resultCanvas.height;
  let sx = 0, sy = 0, sw = W, sh = H;
  if (cropChk.checked && resultBounds) {
    const pad = Math.round(Math.max(resultBounds.w, resultBounds.h) * 0.02);
    sx = Math.max(0, resultBounds.x - pad); sy = Math.max(0, resultBounds.y - pad);
    sw = Math.min(W - sx, resultBounds.w + 2 * pad); sh = Math.min(H - sy, resultBounds.h + 2 * pad);
  }
  const c = document.createElement("canvas"); c.width = sw; c.height = sh;
  const ctx = c.getContext("2d");
  if (bg !== "transparent") { ctx.fillStyle = bg; ctx.fillRect(0, 0, sw, sh); }
  ctx.drawImage(resultCanvas, sx, sy, sw, sh, 0, 0, sw, sh);
  return new Promise((r) => c.toBlob(r, "image/png"));
}

downloadBtn.addEventListener("click", async () => {
  if (!resultCanvas) return;
  const blob = await exportBlob();
  if (!blob) { setStatus("Gagal membuat file PNG.", true); return; }
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url; a.download = origName + "-tanpa-bg.png";
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
});

// ---------- Kontrol UI ----------
removeBtn.addEventListener("click", runRemoval);
resetBtn.addEventListener("click", () => {
  if (busy) return;
  origCanvas = null; fileInput.value = "";
  originalPreview.innerHTML = '<div class="placeholder">Foto asli akan tampil di sini</div>';
  clearResult();
  removeBtn.disabled = true; resetBtn.disabled = true;
  setStatus(""); setProgress(null);
});
fileInput.addEventListener("change", (e) => { const f = e.target.files && e.target.files[0]; if (f) loadFile(f); fileInput.value = ""; });
uploadArea.addEventListener("dragover", (e) => { e.preventDefault(); uploadArea.classList.add("drag"); });
uploadArea.addEventListener("dragleave", () => uploadArea.classList.remove("drag"));
uploadArea.addEventListener("drop", (e) => {
  e.preventDefault(); uploadArea.classList.remove("drag");
  const f = e.dataTransfer.files && e.dataTransfer.files[0]; if (f) loadFile(f);
});
window.addEventListener("dragover", (e) => e.preventDefault());
window.addEventListener("drop", (e) => e.preventDefault());
window.addEventListener("paste", (e) => {
  const items = (e.clipboardData && e.clipboardData.items) || [];
  for (const it of items) if (it.kind === "file" && it.type.startsWith("image/")) { loadFile(it.getAsFile()); break; }
});
document.querySelectorAll(".sw[data-bg]").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".sw[data-bg]").forEach((x) => x.setAttribute("aria-pressed", "false"));
  b.setAttribute("aria-pressed", "true"); bg = b.dataset.bg; applyPreviewBg();
}));
bgColor.addEventListener("input", () => {
  document.querySelectorAll(".sw[data-bg]").forEach((x) => x.setAttribute("aria-pressed", "false"));
  bg = bgColor.value; applyPreviewBg();
});

// Uji otomatis / debugging
window.__removebg = { ready: true, threads: ort.env.wasm.numThreads };
