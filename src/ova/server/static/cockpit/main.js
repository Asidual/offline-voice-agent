// The cockpit's wiring: the WebSocket (protocol in src/ova/server/app.py), the microphone and
// player worklets (as on the engineering page), and one animation-frame loop that redraws the
// panels when the state changed and the two canvases (core.js, scene.js). The state itself lives
// in state.js; panels.js draws it.
import { render } from "./panels.js";

const S = globalThis.OvaCockpitState;
const Core = globalThis.OvaCore;
const Scene = globalThis.OvaScene;
const MIC_CONSTRAINTS = {
  audio: { echoCancellation: true, noiseSuppression: false, autoGainControl: false },
};
const TEXT_ONLY_RATE = 16000; // hello rate when the browser cannot start audio (nothing is sent)
const LISTEN_GRACE_MS = 1500; // after the end-of-turn silence: no turn came of the speech
const FFT_SIZE = 2048; // the microphone analyser (bands for the core)
const LEVEL_FULL = 0.12; // the player's RMS at which the speaking core breathes fully
const DPR_MAX = 1.5;
const FRAME_MS = 1000 / 30; // the animation runs at about 30 fps (the GPU is shared with the model)
const FRAME_SLACK_MS = 4; // so a 60 Hz display draws every second frame
const reduceQuery = matchMedia("(prefers-reduced-motion: reduce)");

const $ = (id) => document.getElementById(id);

let state = S.newState();
let dirty = true;
const view = { scenery: null };

// Live inputs for the core and the scene: the agent's output level from the player worklet, the
// microphone's analyser (on the same stream that goes to the server) and its 12 bands, the start
// of the end-of-turn silence, and the windshield's motion between trip ticks.
export const live = {
  playerLevel: 0, analyser: null, freq: null, ranges: null, floors: Core.newFloors(),
  bands: new Float32Array(Core.NB), eotSilenceMs: null, eotStart: null, connected: false,
};
const motion = Scene.newMotion();
let reduce = reduceQuery.matches;
let scheduled = false;
let lastDraw = -Infinity; // the last frame drawn (rAF time)
let lastBands = null; // the last analyser read (performance.now())
let roadShown = null; // Scene.roadKey of the road picture on the canvas

let ws = null;
let ctx = null;
let player = null;
let mic = null; // {stream, source, node} while Talk is on
let listenTimer = null;

export function apply(ev) {
  state = S.applyEvent(state, ev);
  dirty = true;
  requestFrame();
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
  const analyser = ctx.createAnalyser(); // the core's voice bands, from the stream the server hears
  analyser.fftSize = FFT_SIZE;
  analyser.smoothingTimeConstant = 0.55;
  source.connect(analyser);
  node.connect(ctx.destination); // silent output; keeps the node pulled by the graph
  node.port.onmessage = (e) => {
    if (connected()) ws.send(e.data.buffer);
  };
  mic = { stream, source, node };
  live.floors = Core.newFloors(); // learn this start's room afresh
  lastBands = null;
  live.analyser = analyser;
  live.freq = new Float32Array(analyser.frequencyBinCount);
  live.ranges = Core.bandRanges(ctx.sampleRate, FFT_SIZE);
  renderTalk();
}

function micOff() {
  if (!mic) return;
  mic.stream.getTracks().forEach((t) => t.stop());
  mic.source.disconnect();
  mic.node.disconnect();
  mic.node.port.onmessage = null;
  mic = null;
  live.analyser = null;
  live.bands.fill(0);
  live.eotStart = null;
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
    // the end-of-turn ring: starts when speech stops, cancelled when it starts again
    if (ev.speech) live.eotStart = null;
    else if (state.vad) live.eotStart = performance.now();
    if (!ev.speech) {
      // speech ended: if no turn follows (too short, nothing heard), the core goes back to rest
      const wait = (live.eotSilenceMs ?? 500) + LISTEN_GRACE_MS;
      listenTimer = setTimeout(() => apply({ type: "listen_timeout" }), wait);
    }
  }
  if (ev.type === "llm_delta") Core.pulseAt(((ev.i - 1) % 24) / 24); // a token: a pulse, pole to pole
  if (ev.type === "sentence" && ev.stage === "sent") Core.flash();
  if (ev.type === "trip") Scene.motionTick(motion, ev, performance.now());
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

// One loop for the panels and both canvases, at about 30 fps. It stops while the tab is hidden;
// with reduced motion it draws one still frame per state change (apply) or resize, and does not
// run on. The road is redrawn only when its picture changes (Scene.roadKey).
function requestFrame() {
  if (scheduled || document.hidden) return;
  scheduled = true;
  requestAnimationFrame(frame);
}

function frame(t) {
  scheduled = false;
  if (document.hidden) return;
  if (!reduce && t - lastDraw < FRAME_MS - FRAME_SLACK_MS) {
    requestFrame();
    return;
  }
  lastDraw = t;
  if (dirty) {
    dirty = false;
    render(state, view);
  }
  drawCanvases(t);
  if (!reduce) requestFrame();
}

const canvases = new Map(); // id -> its 2D context

function fit(id) {
  const el = $(id);
  if (!canvases.has(id)) canvases.set(id, el.getContext("2d"));
  const c = canvases.get(id);
  const dpr = Math.min(devicePixelRatio || 1, DPR_MAX);
  const w = el.clientWidth, h = el.clientHeight;
  const W = Math.round(w * dpr), H = Math.round(h * dpr);
  if (el.width !== W || el.height !== H) {
    el.width = W;
    el.height = H;
  }
  c.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { c, w, h, W, H };
}

function drawCanvases(t) {
  const now = performance.now();
  const listening = state.core === "listening";
  if (live.analyser && !reduce) {
    live.analyser.getFloatFrequencyData(live.freq);
    const dt = lastBands === null ? FRAME_MS : Math.min(250, now - lastBands);
    lastBands = now;
    Core.bandLevels(live.freq, live.ranges, live.floors, live.bands, !state.vad, dt);
  }
  let eot = null;
  if (live.eotStart !== null && live.eotSilenceMs && !reduce) {
    const p = (now - live.eotStart) / live.eotSilenceMs;
    if (!listening || state.vad || p > 1.3) live.eotStart = null; // the turn ended (or never came)
    else eot = Math.min(1, p);
  }
  const core = fit("core");
  Core.drawCore(core.c, state.core, {
    w: core.w, h: core.h, reduce, eot,
    bands: listening && live.analyser && !reduce ? live.bands : null,
    level: Math.min(1, live.playerLevel / LEVEL_FULL),
  }, t);

  const trip = state.trip;
  const at = reduce ? motion.to : Scene.motionAt(motion, now);
  const onRoute = !!trip && typeof trip.position_km === "number";
  const shown = onRoute && at !== null ? { ...trip, position_km: at } : trip;
  const scene = Scene.sceneAt(shown, view.scenery);
  const road = fit("road");
  const sv = {
    w: road.w, h: road.h, W: road.W, H: road.H, scene, heading: trip ? trip.heading : null,
    scenery: view.scenery, travelled: at ?? 0,
  };
  const key = Scene.roadKey(sv);
  if (key === roadShown) return; // the car holds still: the picture on the canvas is current
  roadShown = key;
  Scene.drawScene(road.c, sv, t);
  document.body.classList.toggle("tunnel", scene.inTunnel);
}

async function main() {
  const [info, scenery] = await Promise.all([loadJson("api/info"), loadJson("api/scenery")]);
  if (info) {
    live.eotSilenceMs = info.end_of_turn_silence_ms ?? null;
    apply({ type: "record", on: info.record === true }); // later `record` events take over
  }
  view.scenery = scenery;
  dirty = true;
  addEventListener("resize", requestFrame);
  document.addEventListener("visibilitychange", requestFrame);
  reduceQuery.addEventListener("change", (e) => {
    reduce = e.matches;
    requestFrame();
  });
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
  requestFrame();
}

main();
