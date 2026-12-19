// core.js — pemrosesan murni (tanpa DOM), dipakai browser dan tes Node.
export const MODEL_SIZE = 512;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];

/** RGBA 512x512 (Uint8ClampedArray) -> tensor CHW float32 ter-normalisasi ImageNet. */
export function toTensorData(rgba, size = MODEL_SIZE) {
  const n = size * size;
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) {
    out[i] = (rgba[i * 4] / 255 - MEAN[0]) / STD[0];
    out[n + i] = (rgba[i * 4 + 1] / 255 - MEAN[1]) / STD[1];
    out[2 * n + i] = (rgba[i * 4 + 2] / 255 - MEAN[2]) / STD[2];
  }
  return out;
}

function cubicWeights(t) {
  // Catmull-Rom (a = -0.5), titik sampel -1, 0, 1, 2
  const t2 = t * t, t3 = t2 * t;
  return [
    -0.5 * t3 + t2 - 0.5 * t,
    1.5 * t3 - 2.5 * t2 + 1,
    -1.5 * t3 + 2 * t2 + 0.5 * t,
    0.5 * t3 - 0.5 * t2,
  ];
}

function axisTable(srcN, dstN) {
  const idx = new Int32Array(dstN * 4);
  const wgt = new Float32Array(dstN * 4);
  const scale = srcN / dstN;
  for (let d = 0; d < dstN; d++) {
    const s = (d + 0.5) * scale - 0.5;
    const i0 = Math.floor(s);
    const w = cubicWeights(s - i0);
    for (let k = 0; k < 4; k++) {
      idx[d * 4 + k] = Math.min(srcN - 1, Math.max(0, i0 - 1 + k));
      wgt[d * 4 + k] = w[k];
    }
  }
  return { idx, wgt };
}

/** Resize bicubic untuk bidang float (1 kanal), hasil di-clamp ke [0,1]. */
export function resizeBicubic(src, sw, sh, dw, dh) {
  const tx = axisTable(sw, dw), ty = axisTable(sh, dh);
  const tmp = new Float32Array(dw * sh);
  for (let y = 0; y < sh; y++) {
    const row = y * sw, orow = y * dw;
    for (let x = 0; x < dw; x++) {
      const b = x * 4;
      tmp[orow + x] =
        src[row + tx.idx[b]] * tx.wgt[b] + src[row + tx.idx[b + 1]] * tx.wgt[b + 1] +
        src[row + tx.idx[b + 2]] * tx.wgt[b + 2] + src[row + tx.idx[b + 3]] * tx.wgt[b + 3];
    }
  }
  const dst = new Float32Array(dw * dh);
  for (let y = 0; y < dh; y++) {
    const b = y * 4, orow = y * dw;
    const r0 = ty.idx[b] * dw, r1 = ty.idx[b + 1] * dw, r2 = ty.idx[b + 2] * dw, r3 = ty.idx[b + 3] * dw;
    const w0 = ty.wgt[b], w1 = ty.wgt[b + 1], w2 = ty.wgt[b + 2], w3 = ty.wgt[b + 3];
    for (let x = 0; x < dw; x++) {
      const v = tmp[r0 + x] * w0 + tmp[r1 + x] * w1 + tmp[r2 + x] * w2 + tmp[r3 + x] * w3;
      dst[orow + x] = v < 0 ? 0 : v > 1 ? 1 : v;
    }
  }
  return dst;
}

/** Box blur separabel, tepi direplikasi. src -> dst (boleh beda buffer), tmp sebesar src. */
export function boxBlur(src, w, h, r, dst, tmp) {
  const k = 2 * r + 1;
  for (let y = 0; y < h; y++) {
    const o = y * w;
    let s = 0;
    for (let i = -r; i <= r; i++) s += src[o + Math.min(w - 1, Math.max(0, i))];
    for (let x = 0; x < w; x++) {
      tmp[o + x] = s / k;
      s += src[o + Math.min(w - 1, x + r + 1)] - src[o + Math.max(0, x - r)];
    }
  }
  for (let x = 0; x < w; x++) {
    let s = 0;
    for (let i = -r; i <= r; i++) s += tmp[Math.min(h - 1, Math.max(0, i)) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = s / k;
      s += tmp[Math.min(h - 1, y + r + 1) * w + x] - tmp[Math.max(0, y - r) * w + x];
    }
  }
}

/** logit model (512x512) -> alpha [0,1] resolusi W x H (sigmoid + bicubic + kurva). */
export function computeAlpha(logits, W, H, size = MODEL_SIZE) {
  const p = new Float32Array(logits.length);
  for (let i = 0; i < p.length; i++) p[i] = 1 / (1 + Math.exp(-logits[i]));
  const a = resizeBicubic(p, size, size, W, H);
  // kurva smoothstep: buang bayangan tipis di latar, perjelas bagian objek
  const lo = 0.04, hi = 0.96, inv = 1 / (hi - lo);
  for (let i = 0; i < a.length; i++) {
    let t = (a[i] - lo) * inv;
    t = t < 0 ? 0 : t > 1 ? 1 : t;
    a[i] = t * t * (3 - 2 * t);
  }
  return a;
}

/**
 * Gabungkan alpha ke gambar asli dan bersihkan warna tepi (hapus "halo" warna latar lama):
 * piksel semi-transparan diberi warna rata-rata terbobot-alpha dari objek di sekitarnya.
 * Perkiraan warna dihitung pada resolusi rendah (cepat & hemat memori), lalu di-interpolasi.
 */
export function composite(alpha, srcRGBA, W, H) {
  const out = new Uint8ClampedArray(W * H * 4);
  const r = Math.max(2, Math.round(Math.min(W, H) / 150));
  const rr = Math.max(2, r - 1);
  const k = Math.max(1, Math.ceil(Math.max(W, H) / 1024));
  const wl = Math.ceil(W / k), hl = Math.ceil(H / k);
  const A = new Float32Array(wl * hl), R = new Float32Array(wl * hl),
    G = new Float32Array(wl * hl), B = new Float32Array(wl * hl);
  for (let y = 0; y < H; y++) {
    const ly = (y / k) | 0;
    for (let x = 0; x < W; x++) {
      const i = y * W + x, li = ly * wl + ((x / k) | 0), a = alpha[i], p = i * 4;
      A[li] += a; R[li] += srcRGBA[p] * a; G[li] += srcRGBA[p + 1] * a; B[li] += srcRGBA[p + 2] * a;
    }
  }
  const rl = Math.max(1, Math.round(rr / k));
  const tmp = new Float32Array(wl * hl);
  const blurred = [];
  for (const P of [A, R, G, B]) { const d = new Float32Array(wl * hl); boxBlur(P, wl, hl, rl, d, tmp); blurred.push(d); }
  const [bA, bR, bG, bB] = blurred;
  // bagi: warna terbobot-alpha / jumlah alpha (sudah satu skala k*k pada pembilang & penyebut)
  const fr = new Float32Array(wl * hl), fg = new Float32Array(wl * hl), fb = new Float32Array(wl * hl);
  for (let i = 0; i < fr.length; i++) {
    const d = bA[i] + 1e-4 * k * k;
    fr[i] = bR[i] / d; fg[i] = bG[i] / d; fb[i] = bB[i] / d;
  }
  const sample = (P, fx, fy) => {
    const x0 = Math.floor(fx), y0 = Math.floor(fy), tx = fx - x0, ty = fy - y0;
    const xa = Math.min(wl - 1, Math.max(0, x0)), xb = Math.min(wl - 1, Math.max(0, x0 + 1));
    const ya = Math.min(hl - 1, Math.max(0, y0)), yb = Math.min(hl - 1, Math.max(0, y0 + 1));
    return (P[ya * wl + xa] * (1 - tx) + P[ya * wl + xb] * tx) * (1 - ty) +
           (P[yb * wl + xa] * (1 - tx) + P[yb * wl + xb] * tx) * ty;
  };
  for (let y = 0; y < H; y++) {
    const fy = (y + 0.5) / k - 0.5;
    for (let x = 0; x < W; x++) {
      const i = y * W + x, p = i * 4, a = alpha[i];
      if (a >= 0.95) {
        out[p] = srcRGBA[p]; out[p + 1] = srcRGBA[p + 1]; out[p + 2] = srcRGBA[p + 2];
      } else {
        const fx = (x + 0.5) / k - 0.5;
        out[p] = sample(fr, fx, fy); out[p + 1] = sample(fg, fx, fy); out[p + 2] = sample(fb, fx, fy);
      }
      out[p + 3] = Math.round(a * 255);
    }
  }
  return out;
}

/** Kotak pembatas objek (alpha > thr). Mengembalikan null bila kosong. */
export function alphaBounds(rgba, W, H, thr = 8) {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      if (rgba[(y * W + x) * 4 + 3] > thr) {
        if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
      }
    }
  }
  return x1 < 0 ? null : { x: x0, y: y0, w: x1 - x0 + 1, h: y1 - y0 + 1 };
}
