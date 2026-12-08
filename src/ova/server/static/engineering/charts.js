// Inline SVG charts for the demo pages (no libraries). Colours come from CSS classes
// (style.css: .k-<kind> fills, .s-<n> series fills) so light and dark mode swap in one place.
"use strict";

(function (root) {
  // The SVG namespace is an identifier, never fetched; split so the page holds no URL literal.
  const SVG = "http:" + "//www.w3.org/2000/svg";
  const GAP = 2; // surface gap between adjacent fills
  const tip = () => document.getElementById("tooltip");

  function svg(tag, attrs) {
    const n = document.createElementNS(SVG, tag);
    for (const [k, v] of Object.entries(attrs || {})) n.setAttribute(k, String(v));
    return n;
  }

  function hover(node, text) {
    // A tooltip that follows the pointer, plus a <title> for assistive technology.
    const t = svg("title");
    t.textContent = text;
    node.appendChild(t);
    node.addEventListener("mousemove", (e) => {
      const el = tip();
      if (!el) return;
      el.textContent = text;
      el.hidden = false;
      el.style.left = `${e.clientX + 12}px`;
      el.style.top = `${e.clientY + 12}px`;
    });
    node.addEventListener("mouseleave", () => {
      const el = tip();
      if (el) el.hidden = true;
    });
  }

  function fmt(v, unit) {
    if (v === null || v === undefined) return "-";
    return `${Math.round(v)}${unit ? " " + unit : ""}`;
  }

  // One turn as a horizontal stacked bar: segments [{label, start, end, kind}] in ms; `max` is the
  // shared scale (ms) so rows compare; `total` is printed after the bar.
  function timeline(container, segments, opts) {
    const width = container.clientWidth || 640;
    const labelW = 70;
    const plotW = Math.max(100, width - labelW - 8);
    const h = 20;
    const scale = plotW / Math.max(1, opts.max);
    const s = svg("svg", { width, height: h + 4, role: "img", "aria-label": opts.aria || "turn timeline" });
    for (const seg of segments) {
      const x = Math.min(seg.start * scale, plotW - 1);
      const w = Math.max(1, Math.min((seg.end - seg.start) * scale - GAP, plotW - x));  // never past the plot
      const r = svg("rect", { x, y: 2, width: w, height: h, rx: 2, class: `seg k-${seg.kind}` });
      hover(r, `${seg.label}: ${fmt(seg.end - seg.start, "ms")} (${fmt(seg.start)} → ${fmt(seg.end)} ms)`);
      s.appendChild(r);
    }
    const endX = (opts.total || 0) * scale;
    const t = svg("text", { x: Math.min(endX + 6, plotW + 4), y: h - 3, class: "chart-label" });
    t.textContent = opts.total !== undefined ? fmt(opts.total, "ms") : "";
    s.appendChild(t);
    container.replaceChildren(s);
  }

  // Horizontal bars: rows [{label, values: [number|null per series]}]; `series` names (a legend is
  // drawn for two or more); bars start at 0, one shared scale, the value printed after each bar.
  function hbar(container, rows, opts) {
    const series = opts.series || ["value"];
    const unit = opts.unit || "";
    const width = container.clientWidth || 640;
    const labelW = opts.labelWidth || 170;
    const valueW = 70;
    const plotW = Math.max(80, width - labelW - valueW);
    const barH = 14;
    const rowH = series.length * (barH + GAP) + 10;
    const max = Math.max(1, ...rows.flatMap((r) => r.values.filter((v) => typeof v === "number")));
    const scale = plotW / max;
    const s = svg("svg", { width, height: rows.length * rowH + 4, role: "img", "aria-label": opts.aria || "bar chart" });
    rows.forEach((row, i) => {
      const y0 = i * rowH + 4;
      const label = svg("text", { x: labelW - 8, y: y0 + (series.length * (barH + GAP)) / 2 + 4, class: "chart-label", "text-anchor": "end" });
      label.textContent = row.label;
      s.appendChild(label);
      row.values.forEach((v, k) => {
        const y = y0 + k * (barH + GAP);
        if (typeof v !== "number") {
          const na = svg("text", { x: labelW + 4, y: y + barH - 3, class: "chart-label muted" });
          na.textContent = "n/a";
          s.appendChild(na);
          return;
        }
        const w = Math.max(1, v * scale);
        const r = svg("rect", { x: labelW, y, width: w, height: barH, rx: 2, class: `bar s-${k + 1}` });
        hover(r, `${row.label}${series.length > 1 ? " · " + series[k] : ""}: ${fmt(v, unit)}`);
        s.appendChild(r);
        const t = svg("text", { x: labelW + w + 6, y: y + barH - 3, class: "chart-label" });
        t.textContent = fmt(v, unit);
        s.appendChild(t);
      });
    });
    container.replaceChildren(s);
    if (series.length > 1) container.prepend(legend(series.map((name, k) => ({ name, cls: `s-${k + 1}` }))));
  }

  // A legend: [{name, cls}] -> swatch + text (text in the text colour, never the series colour).
  function legend(items) {
    const div = document.createElement("div");
    div.className = "legend";
    for (const it of items) {
      const span = document.createElement("span");
      const sw = document.createElement("span");
      sw.className = `swatch ${it.cls}`;
      span.append(sw, document.createTextNode(it.name));
      div.appendChild(span);
    }
    return div;
  }

  root.OvaCharts = { timeline, hbar, legend };
})(window);
