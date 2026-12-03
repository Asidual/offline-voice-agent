// Browser client for the localhost demo. Protocol: see src/ova/server/app.py.
"use strict";

const MIC_CONSTRAINTS = {
  audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
};

const el = (id) => document.getElementById(id);
const startBtn = el("start");
const stopBtn = el("stop");
const statusEl = el("status");
const transcriptEl = el("transcript");
const latencyBody = el("latency").querySelector("tbody");

let eotSilenceMs = null; // the VAD's end-of-turn silence, from /api/info
let ctx = null;
let stream = null;
let ws = null;
let player = null;
let partialLine = null; // the greyed line showing the current partial transcript
let turnCount = 0;

function setStatus(text) {
  statusEl.textContent = text;
}

function setBackend(label) {
  el("backend").textContent = label;
}

function describeV2V() {
  const eot = eotSilenceMs === null ? "end_of_turn_silence_ms" : `end_of_turn_silence_ms (${eotSilenceMs})`;
  el("v2v-head").title =
    `≈ voice-to-voice = ttfa_ms + ${eot}.\n` +
    "An estimate: the true value (end of speech to first audio) needs the benchmark harness.";
}

async function loadInfo() {
  try {
    const info = await (await fetch("api/info")).json();
    eotSilenceMs = info.end_of_turn_silence_ms;
    setBackend(info.backend_label);
  } catch (err) {
    console.warn("cannot load /api/info", err);
  }
  describeV2V();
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

// --- latency ----------------------------------------------------------------------------

function fmt(v) {
  return typeof v === "number" ? Math.round(v).toString() : "-";
}

function showMetrics(ev) {
  const m = ev.metrics || {};
  if (ev.backend) setBackend(ev.backend);
  turnCount += 1;
  const v2v = typeof m.ttfa_ms === "number" && eotSilenceMs !== null ? m.ttfa_ms + eotSilenceMs : null;
  const tr = document.createElement("tr");
  tr.title = ev.turn_id || "";
  for (const v of [String(turnCount), fmt(m.asr_final_ms), fmt(m.llm_ttft_ms), fmt(m.tts_first_audio_ms), fmt(m.ttfa_ms), fmt(v2v)]) {
    const td = document.createElement("td");
    td.textContent = v;
    tr.appendChild(td);
  }
  tr.lastChild.title = el("v2v-head").title;
  latencyBody.appendChild(tr);
}

// --- server messages --------------------------------------------------------------------

function onEvent(ev) {
  switch (ev.type) {
    case "audio_format":
      player.port.postMessage({ type: "format", sampleRate: ev.sample_rate });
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
      player.port.postMessage({ type: "flush" });
      addLine("system", "", "(agent interrupted)");
      break;
    case "metrics":
      showMetrics(ev);
      break;
    default:
      console.warn("unknown event", ev);
  }
}

// --- start / stop -----------------------------------------------------------------------

async function start() {
  startBtn.disabled = true;
  try {
    ctx = new AudioContext();
    await ctx.audioWorklet.addModule("mic-worklet.js");
    await ctx.audioWorklet.addModule("player-worklet.js");
    stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
  } catch (err) {
    setStatus(`Cannot start audio: ${err.message || err}`);
    await stop();
    return;
  }

  player = new AudioWorkletNode(ctx, "pcm-player", { numberOfInputs: 0, outputChannelCount: [1] });
  player.connect(ctx.destination);
  const mic = new AudioWorkletNode(ctx, "mic-capture", { outputChannelCount: [1] });
  ctx.createMediaStreamSource(stream).connect(mic);
  mic.connect(ctx.destination); // silent output; keeps the node pulled by the graph

  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "hello", sample_rate: ctx.sampleRate }));
    setStatus(`Listening (microphone at ${ctx.sampleRate} Hz). Speak to the agent.`);
    stopBtn.disabled = false;
  };
  ws.onmessage = (e) => {
    if (typeof e.data === "string") {
      onEvent(JSON.parse(e.data));
    } else {
      player.port.postMessage({ type: "audio", samples: new Float32Array(e.data) }, [e.data]);
    }
  };
  ws.onclose = (e) => {
    setStatus(`Disconnected (code ${e.code}${e.reason ? ": " + e.reason : ""}).`);
    stop();
  };
  mic.port.onmessage = (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) ws.send(e.data.buffer);
  };
  player.port.onmessage = (e) => {
    if (ws && ws.readyState === WebSocket.OPEN) {
      ws.send(JSON.stringify({ type: "playback", playing: e.data.playing }));
    }
  };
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
  startBtn.disabled = false;
}

startBtn.addEventListener("click", start);
stopBtn.addEventListener("click", async () => {
  await stop();
  setStatus("Stopped.");
});
loadInfo();
