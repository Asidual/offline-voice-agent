// The cockpit's wiring: the WebSocket (protocol in src/ova/server/app.py), the microphone and
// player worklets (as on the engineering page), the controls (Talk, Sound, Record, Internals, the
// scenario strip, Replay, Drive again) with their keys, and one animation-frame loop that redraws
// the panels when the state changed and the two canvases (core.js, scene.js). The state itself
// lives in state.js; panels.js draws it, timeline.js gives the timeline's lanes and the replay.
import { render } from "./panels.js";

const S = globalThis.OvaCockpitState;
const Core = globalThis.OvaCore;
const Scene = globalThis.OvaScene;
const Timeline = globalThis.OvaTimeline;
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
const REPLAY_FACTOR = 10; // Replay last turn: every delay ten times longer
const INTERNALS_KEY = "ova.cockpit.internals"; // localStorage: "0" when Internals is off
// Labels of the demo stories (scenarios/demo.yaml); another story shows its id.
const STORY_LABELS = {
  "demo-climate": "Climate, with a yes", "demo-range": "Range", "demo-eta": "Arrival time",
  "demo-video": "Video while driving", "demo-remember": "Remember",
};
const STORY_KEYS = 5; // keys 1-5 run the first five stories
const reduceQuery = matchMedia("(prefers-reduced-motion: reduce)");

const $ = (id) => document.getElementById(id);

let state = S.newState();
let dirty = true;
const view = { scenery: null, replaying: false };
// Replay last turn: a scratch state fed the last turn's buffered events on the replay schedule.
// The live state keeps updating underneath (top bar, tiles); a new live turn ends the replay.
let replay = null; // {st, turn (the live turn replayed), plan, next, start, timer}
let stories = []; // ids of the demo stories, in key order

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
let gain = null; // Sound: the player's output gain (the level the core breathes with is before it)
let mic = null; // {stream, source, node} while Talk is on
let listenTimer = null;

export function apply(ev) {
  state = S.applyEvent(state, ev);
  if (replay && state.turn !== replay.turn) stopReplay(); // a new live turn
  dirty = true;
  requestFrame();
}

// What the page shows: the live state, or during a replay the replayed turn and core over it.
function shownState() {
  if (!replay) return state;
  return { ...state, turn: replay.st.turn, core: replay.st.core };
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
  gain = ctx.createGain();
  player.connect(gain);
  gain.connect(ctx.destination);
  renderSound(true);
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

function renderSound(on) {
  const b = $("sound");
  b.disabled = !gain;
  b.setAttribute("aria-pressed", String(!!gain && on));
  b.textContent = gain && on ? "Sound on" : "Sound off";
}

function toggleSound() {
  if (!gain) return;
  const on = gain.gain.value === 0;
  gain.gain.value = on ? 1 : 0;
  renderSound(on);
}

function renderTalk() {
  const b = $("mic");
  b.disabled = !ctx || !connected();
  b.setAttribute("aria-pressed", String(!!mic));
  b.textContent = mic ? "Microphone on" : "Talk to Asid";
}

// --- server ------------------------------------------------------------------------------------

// The core's token pulses and sentence flashes (also for replayed events).
function pulse(ev) {
  if (ev.type === "llm_delta") Core.pulseAt(((ev.i - 1) % 24) / 24); // a token: a pulse, pole to pole
  if (ev.type === "sentence" && ev.stage === "sent") Core.flash();
}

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
  if (!replay) pulse(ev);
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
    const why = `code ${e.code}${e.reason ? ": " + e.reason : ""}`;
    apply({ type: "notice", sticky: true, text: `Disconnected (${why}). Reload the page to reconnect.` });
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

// --- replay ------------------------------------------------------------------------------------

// Re-feed the last turn's buffered events into a scratch state, every delay x10. The caption
// follows the replayed sentences; no audio is played.
function startReplay() {
  const turn = state.turn;
  if (replay || !turn.done || !turn.events.length) return;
  replay = {
    st: S.newState(), turn, plan: Timeline.replaySchedule(turn.events, REPLAY_FACTOR), next: 0,
    start: performance.now(), timer: null,
  };
  view.replaying = true;
  stepReplay();
}

function stepReplay() {
  if (!replay) return;
  const elapsed = performance.now() - replay.start;
  const { plan } = replay;
  while (replay.next < plan.length && plan[replay.next].at_ms <= elapsed) {
    const ev = plan[replay.next++].ev;
    replay.st = S.applyEvent(replay.st, ev);
    pulse(ev);
  }
  dirty = true;
  requestFrame();
  if (replay.next >= plan.length) {
    stopReplay();
    return;
  }
  replay.timer = setTimeout(stepReplay, Math.max(0, plan[replay.next].at_ms - elapsed));
}

function stopReplay() {
  if (!replay) return;
  clearTimeout(replay.timer);
  replay = null;
  view.replaying = false;
  dirty = true;
  requestFrame();
}

// --- controls ----------------------------------------------------------------------------------

function setInternals(on) {
  document.body.classList.toggle("internals", on);
  $("internals").setAttribute("aria-pressed", String(on));
  dirty = true; // the timeline's labels are measured while it shows
  requestFrame();
  try {
    localStorage.setItem(INTERNALS_KEY, on ? "1" : "0");
  } catch (err) {
    // storage refused (private mode): the choice lasts for this page only
  }
}

function storedInternals() {
  try {
    return localStorage.getItem(INTERNALS_KEY) !== "0";
  } catch (err) {
    return true;
  }
}

function runScenario(id) {
  closeMore();
  send({ type: "scenario", id });
}

function closeMore() {
  $("more").open = false;
}

// The story strip (keys 1-5) and the More menu, from /api/scenarios (stories first).
function buildScenarios(list) {
  const strip = $("stories");
  const menu = $("more-menu");
  strip.replaceChildren();
  menu.replaceChildren();
  stories = [];
  for (const s of list || []) {
    const b = document.createElement("button");
    b.type = "button";
    b.className = "btn";
    b.dataset.id = s.id;
    if (s.story) {
      stories.push(s.id);
      b.setAttribute("aria-pressed", "false");
      if (stories.length <= STORY_KEYS) {
        const k = document.createElement("kbd");
        k.textContent = String(stories.length);
        b.appendChild(k);
      }
      b.appendChild(document.createTextNode(STORY_LABELS[s.id] || s.id));
      b.title = s.first_user || "";
      strip.appendChild(b);
    } else {
      b.setAttribute("role", "menuitem");
      const name = document.createElement("b");
      name.textContent = s.id;
      const said = document.createElement("span");
      said.textContent = `${s.first_user || ""}${s.turns > 1 ? ` (${s.turns} turns)` : ""}`;
      b.append(name, said);
      menu.appendChild(b);
    }
    b.addEventListener("click", () => runScenario(s.id));
  }
  $("more").hidden = !menu.children.length;
}

function typing(target) {
  if (!target || !(target instanceof Element)) return false;
  return target.isContentEditable || ["INPUT", "TEXTAREA", "SELECT"].includes(target.tagName);
}

function onKey(e) {
  if (e.key === "Escape") closeMore();
  if (typing(e.target) || e.ctrlKey || e.metaKey || e.altKey || e.repeat) return;
  const n = Number(e.key);
  if (Number.isInteger(n) && n >= 1 && n <= STORY_KEYS && e.key.length === 1) {
    if (stories[n - 1]) runScenario(stories[n - 1]);
  } else if (e.key === "m" || e.key === "M") {
    if (!$("mic").disabled) toggleTalk();
  } else if (e.key === "i" || e.key === "I") {
    setInternals(!document.body.classList.contains("internals"));
  } else {
    return;
  }
  e.preventDefault();
}

function wireControls() {
  $("mic").addEventListener("click", toggleTalk);
  $("sound").addEventListener("click", toggleSound);
  $("record").addEventListener("click", () => send({ type: "record", on: !state.record }));
  $("internals").addEventListener("click", () => setInternals(!document.body.classList.contains("internals")));
  $("scen-stop").addEventListener("click", () => send({ type: "scenario_stop" }));
  $("drive-again").addEventListener("click", () => send({ type: "trip_restart" }));
  $("replay").addEventListener("click", () => (replay ? stopReplay() : startReplay()));
  addEventListener("keydown", onKey);
  addEventListener("pointerdown", (e) => {
    if (!$("more").contains(e.target)) closeMore();
  });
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
    render(shownState(), view);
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
  const core = replay ? replay.st.core : state.core;
  const listening = core === "listening";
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
  const cv = fit("core");
  Core.drawCore(cv.c, core, {
    w: cv.w, h: cv.h, reduce, eot,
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
  sv.keepOut = keepOut; // called only while lamps are drawn (in a tunnel)
  Scene.drawScene(road.c, sv, t);
  document.body.classList.toggle("tunnel", scene.inTunnel);
}

// Where the tunnel lamps may not go, in the road canvas's pixels: above the top bar's bottom,
// and the core's box (read only when a tunnel's lamps are drawn).
function keepOut() {
  const road = $("road").getBoundingClientRect();
  const bar = document.querySelector(".topbar").getBoundingClientRect();
  const core = $("core").getBoundingClientRect();
  return {
    top: bar.bottom - road.top,
    core: { x: core.left - road.left, y: core.top - road.top, w: core.width, h: core.height },
  };
}

async function main() {
  setInternals(storedInternals());
  renderSound(false);
  wireControls();
  const [info, scenery, scenarios] = await Promise.all([
    loadJson("api/info"), loadJson("api/scenery"), loadJson("api/scenarios"),
  ]);
  buildScenarios(Array.isArray(scenarios) ? scenarios : []);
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
