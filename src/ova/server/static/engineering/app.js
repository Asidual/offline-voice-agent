// Browser client for the localhost demo. Protocol: see src/ova/server/app.py.
"use strict";

const MIC_CONSTRAINTS = {
  audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
};
const TEXT_ONLY_RATE = 16000; // hello rate when there is no microphone (nothing is sent)
const RESOURCES_EVERY_MS = 2000;

const el = (id) => document.getElementById(id);
const startBtn = el("start");
const stopBtn = el("stop");
const statusEl = el("status");
const transcriptEl = el("transcript");
const latencyBody = el("latency").querySelector("tbody");
const textInput = el("text-input");
const textSend = el("text-send");
const scenarioSelect = el("scenario-select");
const scenarioRun = el("scenario-run");
const scenarioStop = el("scenario-stop");
const scenarioStatus = el("scenario-status");

let eotSilenceMs = null; // the VAD's end-of-turn silence, from /api/info
let ctx = null;
let stream = null;
let ws = null;
let player = null;
let partialLine = null; // the greyed line showing the current partial transcript
let turnCount = 0;
let scenarioRunning = false;
const storyIds = new Set(); // demo stories: they run in the live session, not a fresh one
const STORY_GROUP = "demo stories (live session)";
const turns = []; // {n, input, cls, metrics, timeline, llm}
let lastVehicle = null;

function setStatus(text) {
  statusEl.textContent = text;
}

function setBackend(label) {
  el("backend").textContent = label;
}

function connected() {
  return ws !== null && ws.readyState === WebSocket.OPEN;
}

function send(obj) {
  if (connected()) ws.send(JSON.stringify(obj));
}

function updateControls() {
  const on = connected();
  textInput.disabled = !on || scenarioRunning;
  textSend.disabled = !on || scenarioRunning;
  scenarioRun.disabled = !on || scenarioRunning || !scenarioSelect.value;
  scenarioStop.disabled = !on || !scenarioRunning;
}

function describeV2V() {
  const eot = eotSilenceMs === null ? "end_of_turn_silence_ms" : `end_of_turn_silence_ms (${eotSilenceMs})`;
  el("v2v-head").title =
    `≈ voice-to-voice = ttfa_ms + ${eot}.\n` +
    "An estimate: the true value (end of speech to first audio) needs the benchmark harness.";
}

// --- system panel -----------------------------------------------------------------------

function kv(dl, key, value) {
  const dt = document.createElement("dt");
  dt.textContent = key;
  const dd = document.createElement("dd");
  dd.textContent = value === null || value === undefined || value === "" ? "-" : String(value);
  dl.append(dt, dd);
}

function renderSystem(sys) {
  const body = el("system-body");
  if (!sys) {
    body.innerHTML = '<p class="note">Not available (the server was started without system data).</p>';
    return;
  }
  const models = document.createElement("table");
  models.innerHTML = "<thead><tr><th>Role</th><th>Model file</th><th>Quant.</th><th>Licence</th></tr></thead>";
  const tb = document.createElement("tbody");
  for (const m of sys.models || []) {
    const tr = document.createElement("tr");
    for (const v of [m.role, m.asset || m.file, m.quant || "-", m.licence || "-"]) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    }
    tb.appendChild(tr);
  }
  models.appendChild(tb);

  const dl = document.createElement("dl");
  const host = sys.host || {};
  kv(dl, "Config", `${sys.config_id} — ${sys.backend_label}`);
  kv(dl, "CPU", host.cpu ? `${host.cpu} (${host.physical_cpus ?? "?"} cores / ${host.logical_cpus ?? "?"} threads)` : null);
  kv(dl, "GPU", (host.gpus || []).map((g) => g.name).join(", "));
  kv(dl, "RAM", host.ram_visible_gb ? `${host.ram_visible_gb} GB` : null);
  kv(dl, "OS", host.os);
  kv(dl, "llama.cpp", sys.llama_cpp && sys.llama_cpp.tag);
  const st = sys.settings || {};
  kv(dl, "LLM", `ctx ${st.ctx}, temperature ${st.temperature}, max tokens ${st.max_tokens}, GPU layers ${st.n_gpu_layers}`);
  kv(dl, "VAD", `end of turn after ${st.end_of_turn_silence_ms} ms of silence; min speech ${st.min_speech_ms} ms`);
  kv(dl, "Start-up", `llama-server ${sys.llm_startup_s ?? "-"} s; ASR + TTS load ${sys.engines_load_s ?? "-"} s`);
  body.replaceChildren(models, dl);
}

async function pollResources() {
  if (document.hidden || !el("system").open) return;
  try {
    const r = await (await fetch("../api/resources")).json();
    const one = (b) => (b ? `CPU ${b.cpu_percent.toFixed(1)} % · RSS ${Math.round(b.rss_mb)} MB` : "not running");
    el("resources").textContent =
      `Agent process: ${one(r.agent)} — llama-server: ${one(r.llm)} — GPU: ${r.gpu}. ` +
      "CPU % is the share of all logical cores.";
  } catch (err) {
    el("resources").textContent = "Resources: unavailable.";
  }
}

async function loadInfo() {
  try {
    const info = await (await fetch("../api/info")).json();
    eotSilenceMs = info.end_of_turn_silence_ms;
    setBackend(info.backend_label);
    renderSystem(info.system);
  } catch (err) {
    console.warn("cannot load /api/info", err);
  }
  describeV2V();
  pollResources();
  setInterval(pollResources, RESOURCES_EVERY_MS);
}

// --- scenarios ----------------------------------------------------------------------------

async function loadScenarios() {
  let items = [];
  try {
    items = await (await fetch("../api/scenarios")).json();
  } catch (err) {
    console.warn("cannot load /api/scenarios", err);
  }
  const groups = new Map();
  storyIds.clear();
  for (const s of items) {
    if (s.story) storyIds.add(s.id);
    const tag = s.story ? STORY_GROUP : (s.tags && s.tags[0]) || "other";
    if (!groups.has(tag)) groups.set(tag, []);
    groups.get(tag).push(s);
  }
  scenarioSelect.replaceChildren();
  // Stories first (as /api/scenarios lists them), then the scenarios by tag.
  const order = ([a], [b]) => (a === STORY_GROUP ? -1 : b === STORY_GROUP ? 1 : a.localeCompare(b));
  for (const [tag, list] of [...groups.entries()].sort(order)) {
    const og = document.createElement("optgroup");
    og.label = tag;
    for (const s of list) {
      const o = document.createElement("option");
      o.value = s.id;
      o.textContent = `${s.id} — “${s.first_user}” (${s.turns} turn${s.turns === 1 ? "" : "s"})`;
      og.appendChild(o);
    }
    scenarioSelect.appendChild(og);
  }
  if (!items.length) {
    const o = document.createElement("option");
    o.textContent = "(no scenarios)";
    o.value = "";
    scenarioSelect.appendChild(o);
  }
  updateControls();
}

function onScenario(ev) {
  const story = storyIds.has(ev.id);
  if (ev.state === "started") {
    scenarioRunning = true;
    scenarioStatus.textContent = `${ev.id}: starting (${story ? "live session" : "fixed trip"})`;
    addLine(
      "system",
      "",
      story
        ? `Story ${ev.id} started: in the live session, from the drive's current state.`
        : `Scenario ${ev.id} started: fresh session, the benchmark's fixed trip; the live session waits.`,
    );
  } else if (ev.state === "turn") {
    scenarioStatus.textContent = `${ev.id}: turn ${ev.index + 1} of ${ev.of}`;
  } else {
    scenarioRunning = false;
    scenarioStatus.textContent = `${ev.id}: ${ev.state}`;
    addLine(
      "system",
      "",
      story
        ? `Story ${ev.id} ${ev.state}. Free conversation goes on in the same session.`
        : `Scenario ${ev.id} ${ev.state}. Back to the live session as it was (live trip).`,
    );
  }
  updateControls();
}

// --- transcript -------------------------------------------------------------------------

function addLine(cls, who, text) {
  const li = document.createElement("li");
  li.className = cls;
  if (who) {
    const w = document.createElement("span");
    w.className = "who";
    w.textContent = who;
    li.appendChild(w);
  }
  li.appendChild(document.createTextNode(text));
  transcriptEl.appendChild(li);
  li.scrollIntoView({ block: "nearest" });
  return li;
}

function showPartial(text) {
  if (partialLine === null) partialLine = addLine("user partial", "You", "");
  partialLine.lastChild.textContent = text + " …";
}

function showTranscript(text) {
  if (partialLine !== null) {
    partialLine.remove();
    partialLine = null;
  }
  addLine("user", "You", text || "(nothing recognised)");
}

function showToolCall(ev) {
  const li = addLine(`tool ${ev.ok ? "ok" : "err"}`, "", "");
  const mark = document.createElement("span");
  mark.className = "mark";
  mark.textContent = ev.ok ? "✓ " : "✗ ";
  li.insertBefore(mark, li.firstChild);
  li.lastChild.textContent = `${ev.name}(${JSON.stringify(ev.arguments)})`;
}

function showPendingCall(ev) {
  // A climate or call action waiting for the driver's yes (nothing has run yet).
  addLine("tool pending", "", `Awaiting confirmation: ${ev.name}(${JSON.stringify(ev.arguments)})`);
}

// --- vehicle ------------------------------------------------------------------------------

const VEHICLE_FIELDS = [
  ["Temperature", (s) => `${s.temperature_c} °C`],
  ["Fan", (s) => `level ${s.fan_level}`],
  ["Volume", (s) => String(s.volume)],
  ["Media", (s) => (s.media_query ? `${s.media_state}: ${s.media_query}` : s.media_state)],
  ["Call", (s) => s.active_call || "none"],
  ["Fuel / range", (s) => `${s.fuel_percent} % · ${s.range_km} km`],
  ["Outside", (s) => `${s.outside_temp_c} °C`],
  ["Clock", (s) => s.clock],
];
const TRIP_FIELDS = [
  ["Destination", (t) => t.destination],
  ["Last place", (t) => t.last_waypoint],
  ["Road", (t) => t.road || "off the route"],
  ["Driven / left", (t) => `${t.km_done} km · ${t.km_left} km`],
  ["Arrival", (t) => `${t.eta} (${t.minutes_left} min)`],
];

function showVehicle(ev) {
  const rows = VEHICLE_FIELDS.map(([k, f]) => [k, f(ev.state)]);
  if (ev.trip) rows.push(...TRIP_FIELDS.map(([k, f]) => [k, f(ev.trip)]));
  else rows.push(["Trip", ev.state.destination ? `to ${ev.state.destination}` : "no trip"]);
  const dl = document.createElement("dl");
  for (const [k, v] of rows) {
    kv(dl, k, v);
    if (lastVehicle && lastVehicle.get(k) !== v) dl.lastChild.classList.add("changed");
  }
  lastVehicle = new Map(rows);
  el("vehicle").replaceChildren(dl);
}

// --- timeline, latency table, summary ---------------------------------------------------

// The end event of each segment names it; kinds pick the colour (style.css .k-*).
const SEGMENTS = {
  asr_final: ["ASR", "asr"],
  llm_request: ["glue", "glue"],
  llm_first_token: ["LLM first token", "llm"],
  tool_start: ["LLM (call)", "llm"],
  tool_done: ["tool", "tool"],
  llm_request_pass2: ["glue", "glue"],
  llm_first_say_char: ["LLM (to speech)", "llm"],
  first_sentence_ready: ["splitter", "splitter"],
  tts_start: ["glue", "glue"],
  tts_first_audio: ["TTS first audio", "tts"],
  first_audio_out: ["to output", "glue"],
};
const KINDS = [["asr", "ASR"], ["llm", "LLM"], ["tool", "tool"], ["splitter", "splitter"], ["tts", "TTS"], ["glue", "our code (glue)"]];

function segmentsOf(timeline) {
  const pts = Object.entries(timeline || {}).sort((a, b) => a[1] - b[1]);
  const out = [];
  for (let i = 1; i < pts.length; i++) {
    const [name, end] = pts[i];
    const [label, kind] = SEGMENTS[name] || [name, "glue"];
    out.push({ label, kind, start: pts[i - 1][1], end });
  }
  return out;
}

function fmt(v) {
  return typeof v === "number" ? Math.round(v).toString() : "-";
}

function llmLine(llm) {
  if (!llm || llm.llm_prompt_tokens === undefined) return "no LLM call (scripted line)";
  const one = (p) =>
    `prompt ${llm[p + "prompt_tokens"]} tok · generated ${llm[p + "gen_tokens"]} tok · ` +
    `prefill ${fmt(llm[p + "prefill_tps"])} tok/s · decode ${fmt(llm[p + "decode_tps"])} tok/s`;
  let s = one("llm_");
  if (llm.llm_pass2_prompt_tokens !== undefined) s += ` — pass 2: ${one("llm_pass2_")}`;
  return s;
}

function renderTimeline() {
  const box = el("timeline");
  // Shared scale: the furthest point of any turn (a turn without audio still has its stages).
  const max = Math.max(1, ...turns.map((t) => Math.max(t.metrics.ttfa_ms ?? 0, ...Object.values(t.timeline || {}))));
  box.replaceChildren();
  for (const t of turns) {
    const row = document.createElement("div");
    row.className = "turn-row";
    const head = document.createElement("div");
    head.className = "turn-head";
    head.textContent =
      `Turn ${t.n} · ${t.input} · ${t.cls.replace("_", " ")}` +
      (t.excluded ? ` · ${t.excluded.replace(/_/g, " ")}: not in the summary` : "");
    const bar = document.createElement("div");
    bar.className = "turn-bar";
    const meta = document.createElement("div");
    meta.className = "note";
    let extra = "";
    if (t.input === "voice" && eotSilenceMs !== null && typeof t.metrics.ttfa_ms === "number") {
      extra = ` — + end-of-turn silence ${eotSilenceMs} ms ≈ voice-to-voice ${fmt(t.metrics.ttfa_ms + eotSilenceMs)} ms`;
    }
    meta.textContent = llmLine(t.llm) + extra;
    row.append(head, bar, meta);
    box.appendChild(row);
    OvaCharts.timeline(bar, segmentsOf(t.timeline), { max, total: t.metrics.ttfa_ms, aria: head.textContent });
  }
}

function addLatencyRow(t) {
  const m = t.metrics;
  const v2v = t.input === "voice" && typeof m.ttfa_ms === "number" && eotSilenceMs !== null ? m.ttfa_ms + eotSilenceMs : null;
  const tr = document.createElement("tr");
  for (const v of [String(t.n), t.input, fmt(m.asr_final_ms), fmt(m.llm_ttft_ms), fmt(m.tts_first_audio_ms), fmt(m.ttfa_ms), fmt(v2v)]) {
    const td = document.createElement("td");
    td.textContent = v;
    tr.appendChild(td);
  }
  tr.lastChild.title = el("v2v-head").title;
  latencyBody.appendChild(tr);
}

const SUMMARY_ROWS = [
  ["TTFA (ms)", (t) => t.metrics.ttfa_ms],
  ["≈ voice-to-voice (ms)", (t) => (t.input === "voice" && eotSilenceMs !== null && typeof t.metrics.ttfa_ms === "number" ? t.metrics.ttfa_ms + eotSilenceMs : null)],
  ["ASR final (ms)", (t) => t.metrics.asr_final_ms],
  ["LLM first token (ms)", (t) => t.metrics.llm_ttft_ms],
  ["TTS first audio (ms)", (t) => t.metrics.tts_first_audio_ms],
  ["LLM decode (tok/s)", (t) => (t.llm ? t.llm.llm_decode_tps : null)],
];

function renderSummary() {
  const input = el("filter-input").value;
  const cls = el("filter-class").value;
  const shown = turns.filter(
    (t) =>
      !t.excluded &&
      (input === "all" || t.input === input) &&
      (cls === "all" || (cls === "model_text" ? t.cls === "model_text" : t.cls !== "model_text")),
  );
  const tb = el("summary").querySelector("tbody");
  tb.replaceChildren();
  for (const [name, get] of SUMMARY_ROWS) {
    const xs = shown.map(get).filter((v) => typeof v === "number");
    const tr = document.createElement("tr");
    for (const v of [name, fmt(OvaStats.percentile(xs, 50)), fmt(OvaStats.percentile(xs, 95)), String(xs.length)]) {
      const td = document.createElement("td");
      td.textContent = v;
      tr.appendChild(td);
    }
    tb.appendChild(tr);
  }
}

function showMetrics(ev) {
  if (ev.backend) setBackend(ev.backend);
  turnCount += 1;
  const t = {
    n: turnCount,
    input: ev.input || "voice",
    cls: ev.turn_class || "scripted",
    metrics: ev.metrics || {},
    timeline: ev.timeline || {},
    llm: ev.llm || {},
    excluded: ev.excluded || null, // e.g. barged_in: shown, but left out of the summary (as ova report)
  };
  turns.push(t);
  addLatencyRow(t);
  renderTimeline();
  renderSummary();
}

// --- server messages --------------------------------------------------------------------

// Events for the cockpit at / (the turn's inner steps, the live trip, Record): not shown here.
const COCKPIT_EVENTS = new Set([
  "vad", "rules", "context", "llm_delta", "llm_done", "answer", "sentence", "memory_saved", "trip", "record",
]);

function onEvent(ev) {
  switch (ev.type) {
    case "audio_format":
      if (player) player.port.postMessage({ type: "format", sampleRate: ev.sample_rate });
      break;
    case "disclosure":
      addLine("agent", "Agent", ev.text);
      break;
    case "partial":
      showPartial(ev.text);
      break;
    case "transcript":
      showTranscript(ev.text);
      break;
    case "tool_call":
      showToolCall(ev);
      break;
    case "pending_call":
      showPendingCall(ev);
      break;
    case "say":
      addLine("agent", "Agent", ev.text);
      break;
    case "stop_audio":
      if (player) player.port.postMessage({ type: "flush" });
      addLine("system", "", "(agent interrupted)");
      break;
    case "metrics":
      showMetrics(ev);
      break;
    case "vehicle_state":
      showVehicle(ev);
      break;
    case "scenario":
      onScenario(ev);
      break;
    case "notice":
      addLine("system", "", ev.text);
      break;
    default:
      if (!COCKPIT_EVENTS.has(ev.type)) console.warn("unknown event", ev);
  }
}

// --- start / stop -----------------------------------------------------------------------

async function start() {
  startBtn.disabled = true;
  let mic = null;
  let audioProblem = null; // set: no audio at all, the agent's replies are shown as text only
  try {
    ctx = new AudioContext();
    await ctx.audioWorklet.addModule("../mic-worklet.js");
    await ctx.audioWorklet.addModule("../player-worklet.js");
  } catch (err) {
    audioProblem = err.message || String(err);
    if (ctx) {
      ctx.close();
      ctx = null;
    }
  }
  if (ctx) {
    try {
      stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
    } catch (err) {
      stream = null; // text only: typed turns and scenarios still work
    }
    player = new AudioWorkletNode(ctx, "pcm-player", { numberOfInputs: 0, outputChannelCount: [1] });
    player.connect(ctx.destination);
  }
  if (stream) {
    mic = new AudioWorkletNode(ctx, "mic-capture", { outputChannelCount: [1] });
    ctx.createMediaStreamSource(stream).connect(mic);
    mic.connect(ctx.destination); // silent output; keeps the node pulled by the graph
  }

  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "hello", sample_rate: stream ? ctx.sampleRate : TEXT_ONLY_RATE }));
    setStatus(
      audioProblem
        ? `Text only, no audio (the browser could not start audio: ${audioProblem}). Type to the agent or run a scenario.`
        : stream
          ? `Listening (microphone at ${ctx.sampleRate} Hz). Speak or type to the agent.`
          : "Text only: microphone unavailable. Type to the agent or run a scenario.",
    );
    stopBtn.disabled = false;
    updateControls();
  };
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      onEvent(JSON.parse(e.data));
    } else if (player) {
      player.port.postMessage({ type: "audio", samples: new Float32Array(e.data) }, [e.data]);
    }
  };
  ws.onclose = (e) => {
    setStatus(`Disconnected (code ${e.code}${e.reason ? ": " + e.reason : ""}).`);
    stop();
  };
  if (mic) {
    mic.port.onmessage = (e) => {
      if (connected()) ws.send(e.data.buffer);
    };
  }
  if (player) {
    player.port.onmessage = (e) => {
      if (typeof e.data.playing === "boolean") send({ type: "playback", playing: e.data.playing });
    };
  }
}

async function stop() {
  stopBtn.disabled = true;
  if (ws) {
    const s = ws;
    ws = null;
    s.onclose = null;
    s.close();
  }
  if (stream) {
    stream.getTracks().forEach((t) => t.stop());
    stream = null;
  }
  if (ctx) {
    const c = ctx;
    ctx = null;
    await c.close();
  }
  player = null;
  partialLine = null;
  scenarioRunning = false;
  startBtn.disabled = false;
  updateControls();
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", async () => {
  await stop();
  setStatus("Stopped.");
});
el("text-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const text = textInput.value.trim();
  if (!text) return;
  send({ type: "text", text });
  textInput.value = "";
});
scenarioSelect.addEventListener("change", updateControls);
scenarioRun.addEventListener("click", () => send({ type: "scenario", id: scenarioSelect.value }));
scenarioStop.addEventListener("click", () => send({ type: "scenario_stop" }));
el("filter-input").addEventListener("change", renderSummary);
el("filter-class").addEventListener("change", renderSummary);
window.addEventListener("resize", renderTimeline);
OvaCharts.legend && el("timeline-legend").replaceWith(
  Object.assign(OvaCharts.legend(KINDS.map(([k, name]) => ({ name, cls: `k-${k}` }))), { id: "timeline-legend" }),
);
loadInfo();
loadScenarios();
renderSummary();
