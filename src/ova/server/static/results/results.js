// Results page: saved benchmark runs (GET /api/runs, /api/runs/<id>), one or two side by side.
"use strict";

const STAGES = ["asr_final_ms", "llm_ttft_ms", "splitter_wait_ms", "tts_first_audio_ms", "orchestration_ms", "ttfa_ms"];
const CRITERIA = ["call", "pending", "state", "refusal", "mentions"];
let runs = [];
let selected = []; // run ids, at most two, in the order picked (A, B)
let renderSeq = 0; // only the latest renderDetail call may draw (fast clicks)

const el = (id) => document.getElementById(id);

function h(tag, attrs, ...children) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (k === "class") n.className = v;
    else n.setAttribute(k, v);
  }
  for (const c of children) n.append(c instanceof Node ? c : document.createTextNode(c ?? ""));
  return n;
}

function f1(v) {
  return typeof v === "number" ? v.toFixed(1) : "-";
}

function rate(r) {
  return r && r.n ? `${r.pass}/${r.n} = ${(r.pass / r.n).toFixed(2)}` : "-";
}

function ratio(num, den) {
  return den ? (num / den).toFixed(2) : "-";
}

function table(head, rows) {
  const t = h("table", {}, h("thead", {}, h("tr", {}, ...head.map((x) => h("th", {}, x)))));
  const tb = h("tbody");
  for (const r of rows) tb.append(h("tr", {}, ...r.map((x) => h("td", {}, x))));
  t.append(tb);
  return t;
}

// --- run list ---------------------------------------------------------------------------

function renderRuns() {
  const tb = el("runs").querySelector("tbody");
  tb.replaceChildren();
  for (const r of runs) {
    const box = h("input", { type: "checkbox", "aria-label": `select ${r.id}` });
    box.checked = selected.includes(r.id);
    box.addEventListener("change", () => toggle(r.id, box.checked));
    const started = (r.started || "").replace("T", " ").slice(0, 16);
    tb.append(
      h("tr", {},
        h("td", {}, box), h("td", {}, h("code", {}, r.id)), h("td", {}, started), h("td", {}, r.backend_label || "-"),
        h("td", {}, r.mode || "-"), h("td", {}, String(r.repeats ?? "-")), h("td", {}, String(r.measured_turns)),
        h("td", {}, r.completed ? "yes" : "NO"), h("td", {}, r.source)),
    );
  }
}

function toggle(id, on) {
  selected = selected.filter((x) => x !== id);
  if (on) selected.push(id);
  if (selected.length > 2) selected = selected.slice(-2);
  renderRuns();
  renderDetail();
}

// --- detail -------------------------------------------------------------------------------

async function fetchDetail(id) {
  const r = await fetch(`../api/runs/${id.split("/").map(encodeURIComponent).join("/")}`);
  if (!r.ok) throw new Error(`${id}: HTTP ${r.status}`);
  return r.json();
}

function latencySection(ds) {
  const names = Object.keys(ds[0].latency.rows);
  const head = ["metric"];
  ds.forEach((_, i) => head.push(`${"AB"[i]} p50`, `${"AB"[i]} p95`, `${"AB"[i]} n`));
  if (ds.length === 2) head.push("B − A p50");
  const rows = names.map((name) => {
    const row = [name];
    for (const d of ds) {
      const s = d.latency.rows[name] || { p50: null, p95: null, n: 0 };
      row.push(f1(s.p50), f1(s.p95), String(s.n));
    }
    if (ds.length === 2) {
      const a = ds[0].latency.rows[name]?.p50;
      const b = ds[1].latency.rows[name]?.p50;
      row.push(typeof a === "number" && typeof b === "number" ? `${b - a >= 0 ? "+" : ""}${(b - a).toFixed(1)}` : "-");
    }
    return row;
  });
  const chart = h("div", { class: "chart" });
  const sec = h("section", {},
    h("h2", {}, "Latency (ms; tokens; tokens/s)"),
    table(head, rows),
    h("h3", {}, "Stage medians (p50, ms)"),
    chart,
    h("p", { class: "note" }, "One bar per stage, not stacked: stage medians do not add up to the TTFA median, " +
      "some stages overlap (the LLM's first token is inside the time to its first spoken character) and " +
      "scripted lines skip the LLM."),
  );
  requestAnimationFrame(() =>
    OvaCharts.hbar(chart, STAGES.map((s) => ({ label: s, values: ds.map((d) => d.latency.rows[s]?.p50 ?? null) }))
      .filter((r) => r.values.some((v) => typeof v === "number")), {  // e.g. no ASR rows in text mode
      unit: "ms",
      series: ds.length > 1 ? ds.map((d, i) => `${"AB"[i]}: ${d.run.id}`) : undefined,
      aria: "stage medians",
    }),
  );
  return sec;
}

function classSection(ds) {
  const classes = [...new Set(ds.flatMap((d) => Object.keys(d.latency.classes)))];
  const head = ["class"];
  ds.forEach((_, i) => head.push(`${"AB"[i]} ttfa p50`, `${"AB"[i]} ttfa p95`, `${"AB"[i]} n`));
  const rows = classes.map((c) => {
    const row = [c.replace("_", " ")];
    for (const d of ds) {
      const s = d.latency.classes[c];
      row.push(f1(s?.ttfa_p50), f1(s?.ttfa_p95), String(s?.n ?? 0));
    }
    return row;
  });
  const r2a = ds.map((d, i) => {
    const x = d.latency.request_to_action;
    return `${"AB"[i]}: ${x.n ? `p50 ${f1(x.p50)} ms, p95 ${f1(x.p95)} ms (n=${x.n})` : "n=0"}`;
  });
  return h("section", {},
    h("h2", {}, "TTFA by turn class"), table(head, rows),
    h("p", { class: "note" }, `Request-to-action (system time, proposal + answer): ${r2a.join(" · ")}.`),
  );
}

function resourcesSection(ds) {
  const rows = ds.map((d, i) => {
    const rss = d.resources.peak_rss_mb || {};
    return [`${"AB"[i]}`, f1(d.resources.cold_start_s), f1(d.resources.engines_load_s),
      Object.entries(rss).map(([k, v]) => `${k} ${v ?? "n/a"} MB`).join(", ") || "-",
      `${d.latency.measured} of ${d.latency.turns}` + (d.skipped_lines ? ` (${d.skipped_lines} unreadable lines)` : "")];
  });
  return h("section", {}, h("h2", {}, "Start-up and memory"),
    table(["run", "cold start (s)", "engines load (s)", "peak RSS", "measured turns"], rows));
}

function scoreBlock(d, label) {
  const box = h("div", { class: "score" }, h("h3", {}, `${label}: ${d.run.id}`));
  if (d.score.status !== "scored") {
    box.append(h("p", { class: "note" }, `Not scored: ${d.score.reason}. Latency only.`));
    return box;
  }
  box.append(h("p", { class: "note" }, `Scores: ${d.score.split_note} (the test split is scored once, at the end).`));
  for (const [split, s] of Object.entries(d.score.summary)) {
    box.append(h("h4", {}, split === "none" ? "Scenarios without a split (smoke)" : `Split: ${split}`));
    const rows = CRITERIA.filter((c) => s.criteria[c]).map((c) => [c, rate(s.criteria[c])]);
    rows.push(["model call accuracy", rate(s.model_call)]);
    if (s.e2e) rows.push(["end-to-end action accuracy", rate(s.e2e)]);
    if (s.yes.n || s.no.n) rows.push(["yes / no recognised", `${rate(s.yes)} · ${rate(s.no)}`]);
    if (s.refusals) {
      const r = s.refusals;
      rows.push(["refusal precision / recall", `${ratio(r.tp, r.given)} / ${ratio(r.tp, r.expected)} (${r.turns} turns)`]);
    }
    box.append(table(["measure", "pass / n = rate"], rows));
    const tags = Object.entries(s.tags).filter(([, v]) => v.call);
    if (tags.length) {
      const chart = h("div", { class: "chart" });
      box.append(h("p", { class: "note" }, "Call accuracy by tag (%)"), chart);
      requestAnimationFrame(() =>
        OvaCharts.hbar(chart, tags.map(([tag, v]) => ({ label: `${tag} (n=${v.call[1]})`, values: [(100 * v.call[0]) / v.call[1]] })), {
          unit: "%", aria: `call accuracy by tag, ${d.run.id}`,
        }),
      );
    }
  }
  return box;
}

function scoreSection(ds) {
  const grid = h("div", { class: ds.length === 2 ? "two-col" : "" });
  ds.forEach((d, i) => grid.append(scoreBlock(d, "AB"[i])));
  return h("section", {}, h("h2", {}, "Scores (deterministic, scenario expectations)"), grid);
}

async function renderDetail() {
  const box = el("detail");
  if (!selected.length) {
    renderSeq++;
    box.replaceChildren(h("p", { class: "note" }, "Select a run above."));
    return;
  }
  const seq = ++renderSeq;
  box.replaceChildren(h("p", { class: "note" }, "Loading…"));
  let ds;
  try {
    ds = await Promise.all(selected.map(fetchDetail));
  } catch (err) {
    if (seq === renderSeq) box.replaceChildren(h("p", { class: "note" }, String(err)));
    return;
  }
  if (seq !== renderSeq) return; // a newer selection is loading
  const who = ds.map((d, i) => `${"AB"[i]} = ${d.run.id} (${d.run.backend_label}, ${d.run.mode}, ${d.run.repeats} repeat${d.run.repeats === 1 ? "" : "s"})`);
  box.replaceChildren(
    h("p", {}, who.join(" — ")),
    latencySection(ds), classSection(ds), resourcesSection(ds), scoreSection(ds),
  );
}

async function load() {
  try {
    runs = await (await fetch("../api/runs")).json();
  } catch (err) {
    el("detail").textContent = `Cannot load the runs: ${err}`;
    return;
  }
  renderRuns();
  renderDetail();
}

load();
