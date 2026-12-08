// The cockpit's wiring: the WebSocket (protocol in src/ova/server/app.py), the microphone and
// player worklets (as on the engineering page), and one redraw per animation frame when the state
// changed. The state itself lives in state.js; panels.js draws it.
import { render } from "./panels.js";

const S = globalThis.OvaCockpitState;
const MIC_CONSTRAINTS = {
  audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
};
const TEXT_ONLY_RATE = 16000; // hello rate when the browser cannot start audio (nothing is sent)
const LISTEN_GRACE_MS = 1500; // after the end-of-turn silence: no turn came of the speech

const $ = (id) => document.getElementById(id);

let state = S.newState();
let dirty = true;
const view = { scenery: null };

// Live inputs for the core and the scene (Task 8 reads them): the agent's output level from the
// player worklet, and the microphone's source node for an analyser.
export const live = { playerLevel: 0, micSource: null, eotSilenceMs: null, connected: false };

let ws = null;
let ctx = null;
let player = null;
let mic = null; // {stream, source, node} while Talk is on
let listenTimer = null;

export function apply(ev) {
  state = S.applyEvent(state, ev);
  dirty = true;
}

export function getState() {
  return state;
}

function connected() {
  return ws !== null && ws.readyState === WebSocket.OPEN;
}

export function send(obj) {
  if (connected()) ws.send(JSON.stringify(obj));
}

// --- audio -------------------------------------------------------------------------------------

async function startAudio() {
  try {
    ctx = new AudioContext();
    await ctx.audioWorklet.addModule("mic-worklet.js");
    await ctx.audioWorklet.addModule("player-worklet.js");
  } catch (err) {
    console.warn("audio unavailable: typed turns only", err);
    if (ctx) ctx.close();
    ctx = null;
    return;
  }
  player = new AudioWorkletNode(ctx, "pcm-player", { numberOfInputs: 0, outputChannelCount: [1] });
  player.connect(ctx.destination);
  player.port.onmessage = (e) => {
    const m = e.data;
    if (typeof m.playing === "boolean") {
      send({ type: "playback", playing: m.playing });
      apply({ type: "playback", playing: m.playing });
    } else if (typeof m.level === "number") {
      live.playerLevel = m.level;
    }
  };
  player.port.postMessage({ type: "meter", on: true });
  // Browsers start an AudioContext suspended until the page is used: resume on the first gesture.
  const resume = () => ctx && ctx.state === "suspended" && ctx.resume();
  addEventListener("pointerdown", resume);
  addEventListener("keydown", resume);
}

async function micOn() {
  if (!ctx) return;
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
  } catch (err) {
    apply({ type: "notice", text: "Microphone blocked: allow it for this page, or type to Asid." });
    return;
  }
  await ctx.resume();
  const source = ctx.createMediaStreamSource(stream);
  const node = new AudioWorkletNode(ctx, "mic-capture", { outputChannelCount: [1] });
  source.connect(node);
  node.connect(ctx.destination); // silent output; keeps the node pulled by the graph
  node.port.onmessage = (e) => {
    if (connected()) ws.send(e.data.buffer);
  };
  mic = { stream, source, node };
  live.micSource = source;
  renderTalk();
}

function micOff() {
  if (!mic) return;
  mic.stream.getTracks().forEach((t) => t.stop());
  mic.source.disconnect();
  mic.node.disconnect();
  mic.node.port.onmessage = null;
  mic = null;
  live.micSource = null;
  renderTalk();
}

export async function toggleTalk() {
  if (mic) micOff();
  else await micOn();
}

function renderTalk() {
  const b = $("mic");
  b.disabled = !ctx || !connected();
  b.setAttribute("aria-pressed", String(!!mic));
  b.textContent = mic ? "Microphone on" : "Talk to Asid";
}

// --- server ------------------------------------------------------------------------------------

function onEvent(ev) {
  if (ev.type === "audio_format" && player) player.port.postMessage({ type: "format", sampleRate: ev.sample_rate });
  if (ev.type === "stop_audio" && player) player.port.postMessage({ type: "flush" });
  if (ev.type === "vad") {
    clearTimeout(listenTimer);
    if (!ev.speech) {
      // speech ended: if no turn follows (too short, nothing heard), the core goes back to rest
      const wait = (live.eotSilenceMs ?? 500) + LISTEN_GRACE_MS;
      listenTimer = setTimeout(() => apply({ type: "listen_timeout" }), wait);
    }
  }
  apply(ev);
}

function connect() {
  ws = new WebSocket(`ws://${location.host}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => {
    ws.send(JSON.stringify({ type: "hello", sample_rate: ctx ? ctx.sampleRate : TEXT_ONLY_RATE }));
    live.connected = true;
    $("text-input").disabled = false;
    $("text-send").disabled = false;
    renderTalk();
  };
  ws.onmessage = (e) => {
    if (typeof e.data === "string") onEvent(JSON.parse(e.data));
    else if (player) player.port.postMessage({ type: "audio", samples: new Float32Array(e.data) }, [e.data]);
  };
  ws.onclose = (e) => {
    live.connected = false;
    micOff();
    $("text-input").disabled = true;
    $("text-send").disabled = true;
    renderTalk();
    apply({ type: "notice", text: `Disconnected (code ${e.code}${e.reason ? ": " + e.reason : ""}). Reload the page to reconnect.` });
  };
}

async function loadJson(url) {
  try {
    return await (await fetch(url)).json();
  } catch (err) {
    console.warn(`cannot load ${url}`, err);
    return null;
  }
}

// --- page --------------------------------------------------------------------------------------

function frame() {
  if (dirty && !document.hidden) {
    dirty = false;
    render(state, view);
  }
  requestAnimationFrame(frame);
}

async function main() {
  const [info, scenery] = await Promise.all([loadJson("api/info"), loadJson("api/scenery")]);
  if (info) {
    live.eotSilenceMs = info.end_of_turn_silence_ms ?? null;
    apply({ type: "record", on: info.record === true }); // later `record` events take over
  }
  view.scenery = scenery;
  dirty = true;
  await startAudio();
  connect();
  $("mic").addEventListener("click", toggleTalk);
  $("text-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("text-input");
    const text = input.value.trim();
    if (!text) return;
    send({ type: "text", text });
    input.value = "";
  });
  requestAnimationFrame(frame);
}

main();
