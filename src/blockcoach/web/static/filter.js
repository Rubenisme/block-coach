"use strict";
// Filter a recording on the phone and upload only what the review needs.
//
// The video plays muted and hidden at a few times normal speed. Five areas
// are watched: the score, the board and each tray slot. An area is sent as a
// small JPEG crop only once it has stood still for a moment, with how long it
// stayed that way. A piece being dragged never stands still, so drag frames
// are never sent, and nothing outside these areas leaves the phone.
//
// Mirrors src/blockcoach/vision/pack.py (filter_video, AreaWatcher); keep the
// constants in step with it.

const FILTER = {
  SAMPLE_FPS: 20,
  STABLE: 3,
  DIFF_LEVEL: 18,
  DIFF_PIXELS: 2,
  WORK_WIDTH: 420,
  SIG: { score: [40, 10], board: [32, 32], slot0: [16, 16], slot1: [16, 16], slot2: [16, 16] },
  QUALITY: { score: 0.85, board: 0.75 },   // slots use the board's
  GEOMETRY_FRAMES: 8,
  RATE: 3,                                  // playback speed while filtering (lowered if frames are skipped)
  MIN_RATE: 0.5,
  MAX_GAP: 0.2,                             // a longer step between samples means frames were skipped: rewind
  MAX_REWINDS: 8,                           // then step through by seeking instead
};

function filterSupported() {
  return "requestVideoFrameCallback" in HTMLVideoElement.prototype && !!window.Blob;
}

function workSize(w, h) {
  if (w <= FILTER.WORK_WIDTH * 1.15) return [w, h];
  return [FILTER.WORK_WIDTH, Math.round((h * FILTER.WORK_WIDTH) / w)];
}

// Grey signature of an area: box-averaged down to a few pixels.
function signature(ctx, [x, y, w, h], [gw, gh]) {
  const d = ctx.getImageData(x, y, w, h).data;
  const acc = new Float32Array(gw * gh), cnt = new Uint32Array(gw * gh);
  for (let yy = 0; yy < h; yy++) {
    const by = Math.min(gh - 1, Math.floor((yy * gh) / h)) * gw;
    for (let xx = 0; xx < w; xx++) {
      const i = (yy * w + xx) * 4;
      const b = by + Math.min(gw - 1, Math.floor((xx * gw) / w));
      acc[b] += 0.299 * d[i] + 0.587 * d[i + 1] + 0.114 * d[i + 2];
      cnt[b]++;
    }
  }
  const out = new Int16Array(gw * gh);
  for (let k = 0; k < out.length; k++) out[k] = Math.round(acc[k] / Math.max(1, cnt[k]));
  return out;
}

function changed(a, b) {
  let n = 0;
  for (let k = 0; k < a.length; k++) if (Math.abs(a[k] - b[k]) > FILTER.DIFF_LEVEL && ++n >= FILTER.DIFF_PIXELS) return true;
  return false;
}

class AreaWatcher {
  constructor(area) { this.area = area; this.reset(); }
  // forget everything: after a gap in sampling nothing may be assumed to have stayed still
  reset() { this.prev = null; this.run = 0; this.runStart = 0; this.ref = null; this.open = null; }
  // Returns a new crop record when the area has just settled, else null.
  step(t, sig) {
    let out = null;
    if (this.ref && changed(sig, this.ref)) {
      this.ref = null; this.open = null; this.run = 1; this.runStart = t;
    } else if (this.prev && !changed(sig, this.prev)) {
      this.run++;
    } else {
      this.run = 1; this.runStart = t;
    }
    if (!this.ref && this.run >= FILTER.STABLE) {
      this.ref = sig;
      this.open = { r: this.area, t0: +this.runStart.toFixed(3), t1: +t.toFixed(3) };
      out = this.open;
    } else if (this.open) {
      this.open.t1 = +t.toFixed(3);
    }
    this.prev = sig;
    return out;
  }
}

const once = (el, ev) => new Promise((res, rej) => {
  const ok = () => { el.removeEventListener("error", bad); res(); };
  const bad = () => { el.removeEventListener(ev, ok); rej(new Error("This recording can't be played in the browser.")); };
  el.addEventListener(ev, ok, { once: true });
  el.addEventListener("error", bad, { once: true });
});

const toBlob = (canvas, q) => new Promise((res) => canvas.toBlob(res, "image/jpeg", q));

function cropCanvas(src, [x, y, w, h]) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  c.getContext("2d").drawImage(src, x, y, w, h, 0, 0, w, h);
  return c;
}

// Returns {pack: Blob, crops, duration, bytes}. onProgress(fraction, message).
// host: an element to show the playing recording in. A video that is not on
// the page gets very few frames delivered in some browsers.
async function filterRecording(file, onProgress, host) {
  const video = document.createElement("video");
  video.className = "filter-preview";
  (host || document.body).appendChild(video);
  video.muted = true; video.playsInline = true; video.preload = "auto";
  video.setAttribute("muted", ""); video.setAttribute("playsinline", "");
  video.src = URL.createObjectURL(file);
  try {
    await once(video, "loadedmetadata");
    const duration = video.duration;
    const [W, H] = workSize(video.videoWidth, video.videoHeight);
    const work = document.createElement("canvas");
    work.width = W; work.height = H;
    const ctx = work.getContext("2d", { willReadFrequently: true });

    // 1. where the board is: a few frames spread over the recording
    onProgress(0, "Finding the board…");
    const fd = new FormData();
    for (let i = 0; i < FILTER.GEOMETRY_FRAMES; i++) {
      video.currentTime = (duration * (i + 0.5)) / FILTER.GEOMETRY_FRAMES;
      await once(video, "seeked");
      ctx.drawImage(video, 0, 0, W, H);
      fd.append("frames", await toBlob(work, 0.9), `f${i}.jpg`);
    }
    const gr = await fetch("/api/geometry", { method: "POST", body: fd });
    const geo = await gr.json().catch(() => ({}));
    if (!gr.ok) throw new Error(geo.detail || "Could not find the board in this recording.");
    const areas = geo.areas;

    // 2. play it through, sending each area once it stands still
    video.currentTime = 0;
    await once(video, "seeked");
    const watchers = Object.keys(FILTER.SIG).map((a) => new AreaWatcher(a));
    const crops = [], pending = [];
    let last = -1, samples = 0, shown = -1;
    const sample = (t) => {
      last = t; samples++;
      ctx.drawImage(video, 0, 0, W, H);
      for (const w of watchers) {
        const rec = w.step(t, signature(ctx, areas[w.area], FILTER.SIG[w.area]));
        if (rec) {
          const q = FILTER.QUALITY[w.area] ?? FILTER.QUALITY.board;
          const k = crops.push(rec) - 1;
          pending.push(toBlob(cropCanvas(work, areas[w.area]), q).then((b) => { crops[k].blob = b; }));
        }
      }
      if (t - shown >= 0.5) {
        shown = t;
        onProgress(Math.min(1, t / duration), "Picking out the useful frames (keep this page open)…");
      }
    };
    // a hidden page gets few frames: pause until it is visible again
    let playing = true;
    const onVis = () => { if (!playing) return; if (document.hidden) video.pause(); else if (!video.ended) video.play().catch(() => {}); };
    document.addEventListener("visibilitychange", onVis);
    // Fast path: play it, sampling the frames as they are shown. If the device
    // skips frames, go back and play slower; if it keeps skipping, give up on
    // playing and step through with seeks instead (slower, but never skips).
    let rewinds = 0, stepFrom = null;
    await new Promise((resolve, reject) => {
      let rewinding = false;
      const onFrame = (_now, meta) => {
        if (stepFrom !== null) return;
        const t = meta.mediaTime;
        if (rewinding) {
          if (!video.ended) video.requestVideoFrameCallback(onFrame);
          return;
        }
        // (the first frame must come from the very start too)
        if (t - Math.max(0, last) > FILTER.MAX_GAP && !video.ended) {
          video.pause();
          if (++rewinds > FILTER.MAX_REWINDS) { stepFrom = Math.max(last, -1 / FILTER.SAMPLE_FPS); resolve(); return; }
          rewinding = true;
          video.playbackRate = Math.max(FILTER.MIN_RATE, video.playbackRate * 0.75);
          once(video, "seeked").then(() => { rewinding = false; if (!document.hidden) video.play().catch(reject); });
          video.currentTime = last >= 0 ? last + 0.5 / FILTER.SAMPLE_FPS : 0;
          video.requestVideoFrameCallback(onFrame);
          return;
        }
        if (t - last >= 1 / FILTER.SAMPLE_FPS - 0.004) sample(t);
        if (!video.ended) video.requestVideoFrameCallback(onFrame);
      };
      video.addEventListener("ended", () => { if (stepFrom === null) resolve(); }, { once: true });
      video.addEventListener("error", () => reject(new Error("Playback failed.")), { once: true });
      video.requestVideoFrameCallback(onFrame);
      video.playbackRate = FILTER.RATE;
      if (!document.hidden) video.play().catch(reject);
    });
    playing = false;
    if (stepFrom !== null) {
      video.pause();
      for (let t = stepFrom + 1 / FILTER.SAMPLE_FPS; t < duration; t += 1 / FILTER.SAMPLE_FPS) {
        video.currentTime = t;
        await once(video, "seeked");
        sample(t);
      }
    }
    document.removeEventListener("visibilitychange", onVis);
    await Promise.all(pending);
    if (!crops.length) throw new Error("Nothing readable was found in this recording.");

    // 3. pack: "BCPK", manifest length, manifest JSON, then the images
    let off = 0;
    const parts = [];
    const list = crops.filter((c) => c.blob).map((c) => {
      const rec = { r: c.r, t0: c.t0, t1: c.t1, off, len: c.blob.size };
      off += c.blob.size; parts.push(c.blob);
      return rec;
    });
    const manifest = {
      version: 1, duration, sample_fps: samples / Math.max(1e-6, duration),
      geometry: { x0: geo.x0, y0: geo.y0, cell: geo.cell, width: geo.width, height: geo.height },
      source: { width: video.videoWidth, height: video.videoHeight }, crops: list,
    };
    const mj = new TextEncoder().encode(JSON.stringify(manifest));
    const head = new Uint8Array(8);
    head.set([66, 67, 80, 75]);   // "BCPK"
    new DataView(head.buffer).setUint32(4, mj.length, true);
    const pack = new Blob([head, mj, ...parts], { type: "application/octet-stream" });
    return { pack, crops: list.length, duration, bytes: pack.size, rewinds, stepped: stepFrom !== null, sampleFps: manifest.sample_fps };
  } finally {
    video.pause();
    URL.revokeObjectURL(video.src);
    video.remove();
  }
}
