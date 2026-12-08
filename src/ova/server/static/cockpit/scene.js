// The windshield: what the car passes (pure, tested in node by tests/server/test_cockpit_js.py)
// and how it is drawn (canvas 2D, ported from the approved prototype
// docs/superpowers/specs/2026-12-08-cockpit-prototype.html). Everything comes from the live `trip`
// events and configs/scenery.yaml (/api/scenery); nothing here invents a position or a speed.
"use strict";

(function (root) {
  const TOWN_KM = 1; // a town's sign shows within ±1 km of its mark
  const PORTAL_KM = 1.2; // a tunnel's portal shows from 1.2 km before its entry
  const FADE_KM = 0.12; // the dark of a tunnel fades in and out over its first and last 120 m
  const SNAP_KM = 3; // a bigger step than this between ticks is a jump (a scenario ended): no slide
  const FIRST_STEP_MS = 1000; // the first change seen is spread over one trip tick
  const STEP_MS = [250, 15000]; // later changes: over the time seen between changes, kept in this range

  const onRoute = (trip) => !!trip && typeof trip.position_km === "number";
  const dirOf = (heading) => (heading === "south" ? -1 : 1);

  /** What the windshield shows at the trip's position: off the route, a generic road. */
  function sceneAt(trip, scenery) {
    if (!onRoute(trip)) return { generic: true, town: null, inTunnel: false, lakeSide: null, km: null };
    const km = trip.position_km;
    const sc = scenery || {};
    const town = (sc.towns || []).find((t) => Math.abs(t.km - km) <= TOWN_KM);
    const inTunnel = (sc.tunnels || []).some(([a, b]) => km >= a && km <= b);
    let lakeSide = null;
    if (sc.lake_side_heading_north && typeof sc.lake_from_km === "number" && km >= sc.lake_from_km) {
      const north = sc.lake_side_heading_north === "left" ? "left" : "right";
      lakeSide = trip.heading === "south" ? (north === "left" ? "right" : "left") : north;
    }
    return { generic: false, town: town ? town.place : null, inTunnel, lakeSide, km };
  }

  /** How deep in a tunnel (`inside`, 0..1) or how close its portal ahead (`ahead`, 0..1). */
  function tunnelPhase(km, heading, tunnels) {
    const dir = dirOf(heading);
    let ahead = 0;
    for (const [a, b] of tunnels || []) {
      if (km >= a && km <= b) return { inside: Math.min(1, (km - a) / FADE_KM, (b - km) / FADE_KM), ahead: 0 };
      const toEntry = dir > 0 ? a - km : km - b;
      if (toEntry > 0 && toEntry < PORTAL_KM) ahead = Math.max(ahead, 1 - toEntry / PORTAL_KM);
    }
    return { inside: 0, ahead };
  }

  // --- motion: the displayed position between the 1 s trip ticks ------------------------------
  // The server's position moves in whole km; the page spreads each step over the time it saw
  // between steps, so the car moves only when the position does. On the route the tracked value is
  // `position_km`; off the route (a generic road) it is `km_done`.

  function newMotion() {
    return { key: null, from: null, to: null, t0: 0, dur: FIRST_STEP_MS, lastChange: null };
  }

  function motionAt(m, now) {
    if (m.to === null) return null;
    const p = Math.min(1, Math.max(0, (now - m.t0) / m.dur));
    return p >= 1 ? m.to : m.from + (m.to - m.from) * p;
  }

  function motionTick(m, trip, now) {
    const route = onRoute(trip);
    const x = !trip ? null : route ? trip.position_km : typeof trip.km_done === "number" ? trip.km_done : null;
    if (x === null) return Object.assign(m, newMotion());
    const key = route ? `r|${trip.heading}` : `g|${trip.to}`;
    if (trip.fixed || m.to === null || key !== m.key || Math.abs(x - m.to) > SNAP_KM) {
      return Object.assign(m, { key, from: x, to: x, t0: now, dur: FIRST_STEP_MS, lastChange: null });
    }
    if (x !== m.to) {
      const seen = m.lastChange === null ? FIRST_STEP_MS : now - m.lastChange;
      Object.assign(m, {
        from: motionAt(m, now), to: x, t0: now, lastChange: now,
        dur: Math.min(STEP_MS[1], Math.max(STEP_MS[0], seen)),
      });
    }
    return m;
  }

  /**
   * What the road picture depends on, as a key: redraw only when it changes. `view`: {W, H (the
   * canvas in device px: a new size clears it), heading, scenery, scene, travelled}. The picture
   * is a pure function of these; a still car keeps the same key.
   */
  function roadKey(view) {
    const s = view.scene || {};
    const at = Math.round((view.travelled || 0) * 10000); // 0.1 m
    return `${view.W}x${view.H}|${view.heading}|${view.scenery ? 1 : 0}|${s.generic}|${s.lakeSide}|${at}`;
  }

  // --- drawing (canvas; not unit tested) -------------------------------------------------------

  const INK = "#E8EEF2";
  const NIGHT = "#0E1A24";

  // A ridge of hills from one edge of the picture towards the road (side -1 left, +1 right).
  function ridge(ctx, side, vx, w, h, hz, par, scale) {
    const span = Math.max(30, side < 0 ? vx - 30 : w - vx - 30);
    const X = (u) => (side < 0 ? u : w - u);
    ctx.beginPath();
    ctx.moveTo(X(0), h * 0.75);
    for (let u = 0; u <= span; u += 24) {
      const k = u + par;
      ctx.lineTo(X(u), hz - scale * (90 + 70 * Math.abs(Math.sin(k * 0.005)) + 30 * Math.sin(k * 0.019)) + (u / span) * 70 * scale);
    }
    ctx.lineTo(X(span), hz);
    ctx.lineTo(X(0), h);
    ctx.fill();
  }

  /**
   * Draw the windshield. `view`: {w, h, scene (sceneAt at the displayed km), heading, scenery,
   * travelled (the motion value: km on the route, km_done off it), keepOut (optional: where the
   * tunnel lamps may not go, {top, core: {x, y, w, h}} or a function that returns it)}. `_t` (the
   * frame time) is not used: the picture moves only when the trip does.
   */
  function drawScene(ctx, view, _t) {
    const { w, h, scene } = view;
    const sc = view.scenery || {};
    const dir = dirOf(view.heading);
    const along = scene.generic ? view.travelled || 0 : scene.km; // where on the road we are
    const phase = dir * along; // grows as the car drives, whichever way
    const lake = scene.lakeSide === "right" ? 1 : scene.lakeSide === "left" ? -1 : 0;
    const hz = h * 0.5;
    const curve = Math.sin(along * 0.55) * 0.6 + Math.sin(along * 1.7) * 0.4;
    const vx = w * 0.5 + curve * w * 0.1;
    const cxAt = (z) => w * 0.5 + (vx - w * 0.5) * (1 - z) * (1 - z);
    const half = (z) => 6 + (w * 0.36 - 6) * z;
    const yAt = (z) => hz + (h - hz) * z;
    const par = along * 40;

    ctx.clearRect(0, 0, w, h);
    let g = ctx.createLinearGradient(0, 0, 0, hz);
    g.addColorStop(0, "#0A1520");
    g.addColorStop(1, "#14304A");
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, w, hz);

    if (lake) {
      ctx.fillStyle = "#12283B"; // the far shore, across the lake
      ctx.beginPath();
      ctx.moveTo(vx + lake * 40, hz);
      for (let u = 40; vx + lake * u >= 0 && vx + lake * u <= w; u += 30) {
        const x = vx + lake * u;
        ctx.lineTo(x, hz - 18 - 26 * Math.abs(Math.sin((x + par * 0.2) * 0.008)));
      }
      ctx.lineTo(lake > 0 ? w : 0, hz);
      ctx.fill();
      ctx.fillStyle = "#0F2131"; // cliffs on the other side
      ridge(ctx, -lake, vx, w, h, hz, par, 1);
      g = ctx.createLinearGradient(0, hz, 0, h); // the lake
      g.addColorStop(0, "#123049");
      g.addColorStop(1, "#0A1824");
      ctx.fillStyle = g;
      ctx.beginPath();
      ctx.moveTo(vx, hz);
      ctx.lineTo(lake > 0 ? w : 0, hz);
      ctx.lineTo(lake > 0 ? w : 0, h);
      ctx.lineTo(cxAt(1) + lake * half(1), h);
      ctx.fill();
      ctx.strokeStyle = "rgba(111,195,201,0.06)";
      ctx.lineWidth = 2;
      for (let i = 0; i < 6; i++) {
        const z = (i + 1) / 7, zz = z * z, y = yAt(zz);
        const xs = cxAt(zz) + lake * (half(zz) + 20), off = (((phase * 155 + i * 53) % 90) + 90) % 90;
        const x0 = xs + lake * off, x1 = x0 + lake * (40 + i * 12);
        ctx.beginPath();
        ctx.moveTo(x0, y);
        ctx.lineTo(Math.max(0, Math.min(w, x1)), y);
        ctx.stroke();
      }
    } else {
      ctx.fillStyle = "#0F2131"; // no lake here: hills on both sides
      ridge(ctx, -1, vx, w, h, hz, par, 0.6);
      ridge(ctx, 1, vx, w, h, hz, par + 300, 0.45);
    }

    ctx.fillStyle = "#0C1A26"; // the road
    ctx.beginPath();
    for (let i = 0; i <= 24; i++) ctx.lineTo(cxAt(i / 24) - half(i / 24), yAt(i / 24));
    for (let i = 24; i >= 0; i--) ctx.lineTo(cxAt(i / 24) + half(i / 24), yAt(i / 24));
    ctx.fill();
    ctx.strokeStyle = "rgba(147,169,187,0.28)";
    ctx.lineWidth = 2;
    for (const s of [-1, 1]) {
      ctx.beginPath();
      for (let i = 0; i <= 24; i++) ctx.lineTo(cxAt(i / 24) + s * half(i / 24), yAt(i / 24));
      ctx.stroke();
    }
    ctx.fillStyle = "rgba(242,179,91,0.30)"; // centre dashes, moving with the km driven
    const dash = ((phase % (1 / 12)) + 1 / 12) % (1 / 12);
    for (let i = 0; i < 12; i++) {
      const p = (i / 12 + dash) % 1, z0 = p * p, z1 = Math.min(1, (p + 0.035) ** 2);
      const y0 = yAt(z0), y1 = yAt(z1), wd = 1 + 7 * z1;
      ctx.fillRect(cxAt(z0) - wd / 2, y0, wd, Math.max(1, y1 - y0));
    }

    if (scene.generic) return; // off the route: no towns, no tunnels
    const tun = tunnelPhase(scene.km, view.heading, sc.tunnels);
    const town = scene.town && (sc.towns || []).find((t) => t.place === scene.town);
    const d = town ? dir * (town.km - scene.km) : -1; // km still to drive to the sign
    if (town && d >= 0 && tun.inside === 0) {
      const z = 1 - d / TOWN_KM, zz = z * z; // a town sign on the right verge
      const sx = cxAt(zz) + half(zz) + 20 + 80 * zz, sy = yAt(zz);
      const sw = 30 + 230 * zz, sh = sw * 0.32;
      ctx.fillStyle = "#3A4A57";
      ctx.fillRect(sx + sw * 0.47, sy - sh * 1.6, Math.max(2, sw * 0.04), sh * 1.6);
      ctx.fillStyle = INK;
      ctx.fillRect(sx, sy - sh * 2.2, sw, sh);
      ctx.strokeStyle = NIGHT;
      ctx.lineWidth = Math.max(1, sw * 0.02);
      ctx.strokeRect(sx + sw * 0.04, sy - sh * 2.2 + sh * 0.12, sw * 0.92, sh * 0.76);
      ctx.fillStyle = NIGHT;
      ctx.font = `600 ${Math.max(6, sh * 0.42)}px Bahnschrift, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(town.place, sx + sw / 2, sy - sh * 1.7);
      ctx.textAlign = "start";
    }
    if (tun.ahead > 0) { // the portal ahead
      const s = 20 + tun.ahead * tun.ahead * w * 0.55;
      ctx.fillStyle = "#081018";
      ctx.beginPath();
      ctx.arc(vx, hz + s * 0.05, s * 0.5, Math.PI, 0);
      ctx.lineTo(vx + s * 0.5, hz + s * 0.05);
      ctx.fill();
      ctx.strokeStyle = "rgba(147,169,187,0.35)";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.arc(vx, hz + s * 0.05, s * 0.5, Math.PI, 0);
      ctx.stroke();
    }
    if (tun.inside > 0) { // inside: a dark vault, two rows of lamps passing overhead
      ctx.fillStyle = `rgba(6,12,18,${0.9 * tun.inside})`;
      ctx.fillRect(0, 0, w, h);
      // the lamps stay below the top bar and off the core (view.keepOut, in canvas pixels)
      const keep = (typeof view.keepOut === "function" ? view.keepOut() : view.keepOut) || { top: 0, core: null };
      const top = Math.max(0, keep.top);
      ctx.save();
      ctx.beginPath();
      ctx.rect(0, top, w, h - top);
      if (keep.core) ctx.rect(keep.core.x, keep.core.y, keep.core.w, keep.core.h);
      ctx.clip("evenodd");
      const lamp = (((phase * 1.5) % (1 / 14)) + 1 / 14) % (1 / 14);
      for (let i = 0; i < 14; i++) {
        const p = (i / 14 + lamp) % 1, z = p * p;
        const y = hz - (hz - top) * 0.92 * z, r = 1.5 + 9 * z;
        ctx.fillStyle = `rgba(242,179,91,${(0.25 + 0.55 * z) * tun.inside})`;
        for (const side of [-1, 1]) {
          const x = cxAt(z) + side * (8 + w * 0.42 * z);
          ctx.beginPath();
          ctx.ellipse(x, y, r * 2.2, r * 0.6, 0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
      ctx.restore();
    }
  }

  const api = { sceneAt, tunnelPhase, newMotion, motionTick, motionAt, roadKey, drawScene };
  if (typeof module !== "undefined" && module.exports) module.exports = api; // tests (node)
  root.OvaScene = api;
})(typeof window !== "undefined" ? window : globalThis);
