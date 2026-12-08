// The neural core: a Fibonacci sphere of 90 nodes, each joined to its 3 nearest, with energy that
// spreads along the edges. Ported from the approved prototype
// (docs/superpowers/specs/2026-12-08-cockpit-prototype.html); here every motion follows the live
// state: the microphone's bands while listening, the token stream while thinking, the player's
// output level while speaking. The band math is pure and tested in node
// (tests/server/test_cockpit_js.py); the drawing is not.
"use strict";

(function (root) {
  // --- microphone bands: 12 log-spaced bands, 90 Hz to 4 kHz, RMS over an adaptive floor ------
  const NB = 12;
  const F_LO = 90;
  const F_HI = 4000;
  const RANGE_DB = 30; // band level 1 at this many dB over the floor (after a 6 dB margin)
  const MARGIN_DB = 6;
  const FLOOR_MIN_DB = -100; // the floor never goes below this
  const WARM_MS = 300; // after the mic starts, the floor only learns the room (the window fills)
  const FALL_MS = 400; // the floor falls with this time constant (one low frame cannot collapse it)
  const RISE_MS = 4000; // and rises with this one, only while nobody speaks
  const SMOOTH_MS = 39; // the bands' own smoothing
  const FRAME_MS = 1000 / 60; // the frame time when none is given

  /** The analyser bins [first, last] of each band, for `getFloatFrequencyData`. */
  function bandRanges(sampleRate, fftSize) {
    const hz = sampleRate / fftSize;
    const out = [];
    for (let b = 0; b < NB; b++) {
      const lo = F_LO * Math.pow(F_HI / F_LO, b / NB);
      const hi = F_LO * Math.pow(F_HI / F_LO, (b + 1) / NB);
      const k0 = Math.floor(lo / hz);
      out.push([k0, Math.max(k0, Math.ceil(hi / hz))]);
    }
    return out;
  }

  /** A fresh noise floor (one per microphone start). */
  function newFloors() {
    return { db: new Float32Array(NB).fill(NaN), warm: 0 };
  }

  /**
   * Update `out` (12 values, 0..1) from one analyser frame in dB, `dtMs` after the last one. Each
   * band is the RMS of its bins over that band's noise floor. A frame with a non-finite bin (a
   * zero-magnitude bin: the stream has not started, or digital silence) is skipped. For the first
   * WARM_MS of real frames the floor just follows the level (the analyser's window is still
   * filling); then it falls and rises with time constants, rising only when `adapt` (no speech),
   * so a steady cabin noise sinks into it and a voice does not.
   */
  function bandLevels(db, ranges, floors, out, adapt, dtMs = FRAME_MS) {
    const dt = Math.max(0, dtMs);
    const levels = [];
    for (let b = 0; b < NB; b++) {
      const [k0, k1] = ranges[b];
      let sum = 0;
      let n = 0;
      for (let k = k0; k <= k1 && k < db.length; k++) {
        if (!Number.isFinite(db[k])) return out;
        const a = Math.pow(10, db[k] / 20);
        sum += a * a;
        n++;
      }
      levels.push(10 * Math.log10((n ? sum / n : 0) + 1e-12));
    }
    const warming = floors.warm < WARM_MS;
    floors.warm += dt;
    const fall = 1 - Math.exp(-dt / FALL_MS);
    const rise = 1 - Math.exp(-dt / RISE_MS);
    const smooth = 1 - Math.exp(-dt / SMOOTH_MS);
    for (let b = 0; b < NB; b++) {
      const level = levels[b];
      let floor = floors.db[b];
      if (warming || Number.isNaN(floor)) floor = level;
      else if (level < floor) floor += (level - floor) * fall;
      else if (adapt) floor += (level - floor) * rise;
      floors.db[b] = Math.max(FLOOR_MIN_DB, floor);
      const v = warming ? 0 : Math.min(1, Math.max(0, (level - floors.db[b] - MARGIN_DB) / RANGE_DB));
      out[b] += (v - out[b]) * smooth;
    }
    return out;
  }

  // --- the sphere -----------------------------------------------------------------------------
  const N = 90;
  const C = { amber: [242, 179, 91], teal: [111, 195, 201], rose: [231, 122, 138], mute: [147, 169, 187] };
  const nodes = [];
  const edges = [];
  const energy = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    const y = 1 - (2 * (i + 0.5)) / N, r = Math.sqrt(1 - y * y), phi = i * 2.399963;
    nodes.push([Math.cos(phi) * r, y, Math.sin(phi) * r]);
  }
  for (let i = 0; i < N; i++) {
    const d = nodes
      .map((p, j) => [j, (p[0] - nodes[i][0]) ** 2 + (p[1] - nodes[i][1]) ** 2 + (p[2] - nodes[i][2]) ** 2])
      .filter(([j]) => j !== i)
      .sort((a, b) => a[1] - b[1]);
    for (const [j] of d.slice(0, 3)) if (!edges.some(([a, b]) => (a === i && b === j) || (a === j && b === i))) edges.push([i, j]);
  }
  const core = { level: 0, rot: 0, hue: [...C.mute], lean: 0, squeeze: 0, flash: 0, ripples: [], lastT: null, nextRipple: 0, nextPulse: 0 };

  function pulse(k = 1) {
    for (let n = 0; n < k; n++) energy[(Math.random() * N) | 0] = 1;
  }

  /** A token pulse at a latitude (0 = top, 1 = bottom): thinking runs pole to pole. */
  function pulseAt(frac) {
    const cand = [];
    for (let i = 0; i < N; i++) if (Math.abs((1 - nodes[i][1]) / 2 - frac) < 0.07) cand.push(i);
    if (cand.length) energy[cand[(Math.random() * cand.length) | 0]] = 1;
  }

  /** A sentence starts playing: one ring goes out. */
  function flash() {
    core.flash = 1;
  }

  const rgba = (c, a) => `rgba(${c[0] | 0},${c[1] | 0},${c[2] | 0},${a})`;

  // The well and the glow as unit gradients (radius 1 at the origin), drawn under a scale by R:
  // made once per context (the glow once per colour), not on every frame.
  const grads = { ctx: null, well: null, glow: new Map() };
  function gradients(ctx, col) {
    if (grads.ctx !== ctx) {
      grads.ctx = ctx;
      grads.well = ctx.createRadialGradient(0, 0, 0.2, 0, 0, 1.7);
      grads.well.addColorStop(0, "rgba(10,21,32,0.85)");
      grads.well.addColorStop(1, "rgba(10,21,32,0)");
      grads.glow.clear();
    }
    const key = col.map((v) => Math.round(v)).join(",");
    let glow = grads.glow.get(key);
    if (!glow) {
      if (grads.glow.size >= 64) grads.glow.clear(); // colours seen while the hue eases
      glow = ctx.createRadialGradient(0, 0, 0.1, 0, 0, 1.4);
      glow.addColorStop(0, rgba(col, 1));
      glow.addColorStop(1, rgba(col, 0));
      grads.glow.set(key, glow);
    }
    return { well: grads.well, glow };
  }
  const ease = (k, f) => 1 - Math.pow(1 - k, f); // a per-frame easing `k`, for `f` 60 Hz frames

  /**
   * Draw the core. `mode`: idle, listening, thinking, speaking, held or blocked (State.core).
   * `inputs`: {w, h, bands (12 values 0..1, or null), level (player output 0..1), eot (the
   * end-of-turn ring 0..1, or null), reduce (a still frame: no motion)}. `t`: the frame time, ms.
   */
  function drawCore(ctx, mode, inputs, t) {
    const { w, h, reduce } = inputs;
    const f = reduce || core.lastT === null ? 1 : Math.min(4, Math.max(0, (t - core.lastT) / (1000 / 60)));
    core.lastT = t;
    ctx.clearRect(0, 0, w, h);
    const bands = inputs.bands;
    const voice = mode === "listening" && bands !== null;
    let target;
    if (mode === "listening") {
      let s = 0;
      if (voice) for (const v of bands) s += v;
      target = 0.2 + (0.8 * s) / NB;
    } else if (mode === "speaking") target = 0.3 + 0.7 * (inputs.level || 0);
    else if (mode === "thinking") target = 0.25;
    else if (mode === "held") target = 0.15;
    else target = 0.05;
    const want = mode === "listening" ? C.teal : mode === "blocked" ? C.rose : mode === "idle" ? C.mute : C.amber;
    if (reduce) {
      core.level = target;
      core.hue = [...want];
      core.lean = mode === "listening" ? 1 : 0;
      core.squeeze = mode === "blocked" ? 1 : 0;
      core.flash = 0;
      core.ripples = [];
      energy.fill(0);
    } else {
      core.level += (target - core.level) * ease(0.2, f);
      for (let k = 0; k < 3; k++) core.hue[k] += (want[k] - core.hue[k]) * ease(0.12, f);
      core.lean += ((mode === "listening" ? 1 : 0) - core.lean) * ease(0.08, f);
      core.squeeze += ((mode === "blocked" ? 1 : 0) - core.squeeze) * ease(0.15, f);
      core.flash *= Math.pow(0.92, f);
    }
    const col = core.hue;
    const cx = w / 2, cy = h / 2;
    const R = Math.min(w, h) * 0.34 * (1 + core.level * 0.08 + core.lean * 0.05 - core.squeeze * 0.06);
    const spin = mode === "held" || mode === "blocked" ? 0 : mode === "thinking" ? 0.012 : mode === "listening" ? 0.0015 : 0.004;
    if (!reduce) core.rot += spin * f;

    if (!(R > 0)) return; // no room (the canvas has no size yet)
    // a dark well behind the core keeps the road from running through it; then the glow
    const { well, glow } = gradients(ctx, col.map((v) => Math.round(v)));
    ctx.save();
    ctx.translate(cx, cy);
    ctx.scale(R, R);
    ctx.fillStyle = well;
    ctx.fillRect(-cx / R, -cy / R, w / R, h / R);
    ctx.globalAlpha = 0.08 + core.level * 0.22;
    ctx.fillStyle = glow;
    ctx.fillRect(-cx / R, -cy / R, w / R, h / R);
    ctx.restore();
    if (mode === "held") { // the gate: one still dashed ring while code waits for yes or no
      ctx.setLineDash([14, 10]);
      ctx.lineWidth = 3;
      ctx.strokeStyle = rgba(C.amber, 0.85);
      ctx.beginPath();
      ctx.arc(cx, cy, R * 1.18, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);
    }
    if (inputs.eot !== null && inputs.eot !== undefined) { // the end-of-turn ring fills during the silence
      ctx.lineWidth = 6;
      ctx.strokeStyle = rgba(C.teal, 0.95);
      ctx.beginPath();
      ctx.arc(cx, cy, R * 1.12, -Math.PI / 2, -Math.PI / 2 + Math.min(1, inputs.eot) * Math.PI * 2);
      ctx.stroke();
    }
    if (core.flash > 0.05) { // a sentence starts playing
      ctx.lineWidth = 3;
      ctx.strokeStyle = rgba(C.amber, core.flash * 0.8);
      ctx.beginPath();
      ctx.arc(cx, cy, R * (1.05 + (1 - core.flash) * 0.35), 0, Math.PI * 2);
      ctx.stroke();
    }
    if (!reduce && mode === "listening" && t >= core.nextRipple) {
      core.ripples.push(0);
      core.nextRipple = t + 430;
    }
    core.ripples = core.ripples.filter((r) => r < 1);
    ctx.lineWidth = 2;
    for (let i = 0; i < core.ripples.length; i++) {
      core.ripples[i] += 0.012 * f;
      ctx.strokeStyle = rgba(C.teal, 0.35 * Math.max(0, 1 - core.ripples[i]));
      ctx.beginPath();
      ctx.arc(cx, cy, R * (1 + core.ripples[i] * 0.7), 0, Math.PI * 2);
      ctx.stroke();
    }
    if (!reduce) {
      for (const [a, b] of edges) {
        if (energy[a] > 0.35 && energy[b] < energy[a] * 0.6) energy[b] = energy[a] * 0.6;
        else if (energy[b] > 0.35 && energy[a] < energy[b] * 0.6) energy[a] = energy[b] * 0.6;
      }
      const decay = Math.pow(0.93, f);
      for (let i = 0; i < N; i++) energy[i] *= decay;
      if (voice && core.level > 0.3 && t >= core.nextPulse) { // a voice is heard: sparks
        pulse(1);
        core.nextPulse = t + 70;
      }
    }

    const cr = Math.cos(core.rot), sr = Math.sin(core.rot);
    const tilt = 0.38 - core.lean * 0.18, ct = Math.cos(tilt), st = Math.sin(tilt);
    const breathe = mode === "speaking" && !reduce ? (inputs.level || 0) * 0.12 : 0;
    const P = nodes.map(([x, y, z]) => {
      let rf = 1;
      if (voice) rf += bands[Math.min(NB - 1, (((y + 1) / 2) * NB) | 0)] * 0.32;
      else rf += breathe; // speaking: radial breathing with the voice's level
      const X = x * rf, Y = y * rf, Z = z * rf;
      const x1 = X * cr + Z * sr, z1 = -X * sr + Z * cr;
      const y2 = Y * ct - z1 * st, z2 = Y * st + z1 * ct;
      return [cx + x1 * R, cy + y2 * R, Math.max(0, Math.min(1, (z2 / rf + 1) / 2))];
    });
    for (const [a, b] of edges) {
      const e = Math.max(energy[a], energy[b]), d = (P[a][2] + P[b][2]) / 2;
      if (d < 0.42 && e < 0.3) continue; // cull the back face: keeps it readable over video
      ctx.strokeStyle = rgba(col, 0.35 + 0.35 * d + 0.5 * e);
      ctx.lineWidth = 2 + 1.8 * e;
      ctx.beginPath();
      ctx.moveTo(P[a][0], P[a][1]);
      ctx.lineTo(P[b][0], P[b][1]);
      ctx.stroke();
    }
    for (let i = 0; i < N; i++) {
      const [x, y, d] = P[i], e = energy[i];
      if (d < 0.42 && e < 0.3) continue;
      ctx.fillStyle = rgba(e > 0.4 ? [255, 236, 200] : col, Math.min(1, 0.45 + 0.5 * d + e));
      ctx.beginPath();
      ctx.arc(x, y, 2 + 2.5 * d + 4 * e, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  const api = { NB, bandRanges, newFloors, bandLevels, pulse, pulseAt, flash, drawCore };
  if (typeof module !== "undefined" && module.exports) module.exports = api; // tests (node)
  root.OvaCore = api;
})(typeof window !== "undefined" ? window : globalThis);
