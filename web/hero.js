"use strict";

// The hero scene: a GPU memory bar made of dithered pixel blocks. Weights fill it in white, then
// the KV cache grows in orange as the context climbs 4K -> 32K -> 128K. When it overflows, a second
// GPU slides in and the load splits. About 8 seconds, then it loops. No libraries.
(function () {
  const canvas = document.getElementById("hero-canvas");
  if (!canvas || !canvas.getContext) return;
  const ctx = canvas.getContext("2d");
  const W = 320, H = 124;
  canvas.width = W;
  canvas.height = H;

  const COLS = 48, ROWS = 5, CELL = 6;            // one bar: 48 x 5 blocks of 6 px
  const BAR_W = COLS * CELL, BAR_H = ROWS * CELL;
  const X0 = (W - BAR_W) / 2;
  const WHITE = "#f4f4f5", ORANGE = "#ff8a3d", EMPTY_A = "#26262a", EMPTY_B = "#1b1b1e", FRAME = "#3a3a40";
  const LOOP = 8000;
  const WEIGHTS = 0.42;                            // share of one GPU's memory the weights take
  const KV_PER_K = 0.0065;                         // share of one GPU's memory per 1K tokens of context

  // 4x4 Bayer matrix: the ordered-dither threshold of a pixel.
  const BAYER = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
  const clamp = (v, lo = 0, hi = 1) => Math.min(hi, Math.max(lo, v));
  const lerp = (a, b, t) => a + (b - a) * t;
  const ease = (t) => t * t * (3 - 2 * t);

  const hud = {
    tokens: document.getElementById("hud-tokens"),
    state: document.getElementById("hud-state"),
  };
  let lastTokens = "", lastState = "";

  // Fill a bar whose first `a` (0..1) is white and next `b` is orange, the rest empty.
  function bar(x, y, a, b, time) {
    const shift = Math.floor(time / 90);
    for (let c = 0; c < COLS; c++) {
      const lo = c / COLS, hi = (c + 1) / COLS;
      const white = clamp((a - lo) * COLS), orange = clamp((a + b - lo) * COLS) - white;
      const cx = x + c * CELL;
      for (let r = 0; r < ROWS; r++) {
        const cy = y + r * CELL;
        if (white >= 1) { ctx.fillStyle = WHITE; ctx.fillRect(cx, cy, CELL - 1, CELL - 1); continue; }
        if (white === 0 && orange >= 1) { ctx.fillStyle = ORANGE; ctx.fillRect(cx, cy, CELL - 1, CELL - 1); continue; }
        for (let py = 0; py < CELL - 1; py++) {
          for (let px = 0; px < CELL - 1; px++) {
            const t = (BAYER[((py + r) & 3) * 4 + ((px + c + shift) & 3)] + 0.5) / 16;
            ctx.fillStyle = t < white ? WHITE : t < white + orange ? ORANGE
              : ((px + py) & 1 ? EMPTY_A : EMPTY_B);
            ctx.fillRect(cx + px, cy + py, 1, 1);
          }
        }
      }
    }
    // the chip: a thin frame and pins
    ctx.strokeStyle = FRAME;
    ctx.lineWidth = 1;
    ctx.strokeRect(x - 3.5, y - 3.5, BAR_W + 6, BAR_H + 6);
    ctx.fillStyle = FRAME;
    for (let p = 0; p < 12; p++) {
      ctx.fillRect(x + 6 + p * 24, y - 7, 3, 3);
      ctx.fillRect(x + 6 + p * 24, y + BAR_H + 4, 3, 3);
    }
  }

  // A row of orange blocks below GPU 1: the part of the cache that does not fit.
  function spill(x, y, amount, time) {
    const cells = Math.round(clamp(amount) * COLS);
    for (let c = 0; c < cells; c++) {
      if (((c * 7 + Math.floor(time / 120)) % 5) === 0) continue;   // flicker
      ctx.fillStyle = ORANGE;
      ctx.fillRect(x + c * CELL, y, CELL - 1, CELL - 1);
    }
  }

  function frame(u, time) {
    const s = ease(clamp((u - 5000) / 1000));                         // second GPU: 0 -> 1
    const sweep = ease(clamp(u / 900));
    const climb = clamp((u - 900) / 3700);
    const k = u < 900 ? 0 : climb < 0.45 ? lerp(4, 32, climb / 0.45) : lerp(32, 128, (climb - 0.45) / 0.55);
    const cache = k * KV_PER_K;
    const weights = WEIGHTS * sweep;
    const over = Math.max(0, weights + cache - 1);

    ctx.clearRect(0, 0, W, H);
    const fade = clamp(u / 250) * clamp((LOOP - u) / 600);
    ctx.globalAlpha = fade;

    const y1 = lerp(46, 12, s), y2 = 74;
    // GPU 1: weights, then cache, until it is full; after the split each GPU holds half of both.
    const a1 = lerp(weights, weights / 2, s);
    const b1 = lerp(Math.min(cache, 1 - weights), cache / 2, s);
    bar(X0, y1, a1, b1, time);
    if (over > 0) spill(X0, y1 + BAR_H + 10, over * (1 - s), time);
    if (s > 0) {
      const x2 = X0 + (1 - s) * (W - X0);
      ctx.globalAlpha = fade * s;
      bar(x2, y2, weights / 2 * s, cache / 2 * s, time);
    }
    ctx.globalAlpha = 1;

    const tokens = u < 900 ? "" : `${Math.round(k)}K tokens`;
    let state = "Weights load first";
    if (u >= 900) state = "The KV cache grows with the context";
    if (over > 0 && s === 0) { state = "Out of memory on 1 GPU"; }
    if (s > 0 && s < 1) state = "A second GPU slides in";
    if (s === 1) state = "Fits on 2 GPUs";
    if (tokens !== lastTokens) { hud.tokens.textContent = tokens || "weights"; lastTokens = tokens; }
    if (state !== lastState) {
      // the GPU count, when the line has one, is the orange part
      const parts = state.split(/(\d+ GPUs?)/);
      hud.state.replaceChildren(...parts.filter(Boolean).map((text, i) => {
        if (!/^\d+ GPUs?$/.test(text)) return document.createTextNode(text);
        const n = document.createElement("span");
        n.className = "n";
        n.textContent = text;
        return n;
      }));
      lastState = state;
    }
  }

  const still = matchMedia("(prefers-reduced-motion: reduce)");
  let raf = 0, start = 0, visible = true;

  function tick(now) {
    if (!start) start = now;
    frame((now - start) % LOOP, now);
    raf = visible && !document.hidden ? requestAnimationFrame(tick) : 0;
  }

  function play() {
    if (still.matches) { cancelAnimationFrame(raf); raf = 0; frame(6700, 0); return; }
    if (!raf) raf = requestAnimationFrame(tick);
  }

  if ("IntersectionObserver" in window) {
    new IntersectionObserver((entries) => { visible = entries[0].isIntersecting; if (visible) play(); }).observe(canvas);
  }
  document.addEventListener("visibilitychange", () => { if (!document.hidden) play(); });
  still.addEventListener("change", play);
  window.__hero = { frame };   // for the browser checks
  play();
})();
