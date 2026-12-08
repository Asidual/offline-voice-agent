// The cockpit's client state: every server event (protocol in src/ova/server/app.py) folded into
// one plain object that panels.js draws. No DOM here: tests run it in node
// (tests/server/test_cockpit_js.py). `applyEvent` updates the state in place and returns it.
//
// Client-side events, never sent by the server: {type:"playback", playing} from the player
// worklet, {type:"listen_timeout"} when speech ended but no turn followed (main.js), and a
// `notice` with `sticky: true` (the connection closed).
"use strict";

(function (root) {
  // The value of a form key that the model has not finished writing. A string value that is
  // still being written shows its text so far instead (the reply streams word by word).
  const PENDING = "…pending";
  const FORM_KEYS = ["in_scope", "call", "say", "remember"];
  // Events that belong to the session, not to a turn (kept out of `turn.events`).
  const SESSION_EVENTS = new Set([
    "trip", "record", "notice", "scenario", "audio_format", "disclosure", "playback", "listen_timeout",
  ]);

  function newTurn() {
    return {
      id: null,
      heard: "",
      heardFinal: false,
      typed: true,
      rules: null, // {stage, hit: null | {rule, kind}}
      context: null, // {pass, facts: <count>, history_turns}
      passes: [], // [{pass, raw, deltas, header_at, gen_tokens, decode_tps, t_first, t_last, t_done}]
      form: emptyForm(),
      formCurrent: null, // the form key being written, or null
      action: null, // {name, arguments, ok, result, pass}
      gate: null, // null | "held" | "released" | "cancelled" | "dropped"
      carried: false, // the held call came from the previous turn (this turn may answer it)
      asked: false, // the held call's question has been sent to the driver
      pendingHere: false, // this turn proposed the held call
      answer: null, // "yes" | "no" | "dropped": the code's reading of the driver's answer
      dropped: null, // {name, arguments}: the held call this turn dropped (neither yes nor no, or a rule hit)
      sentences: [], // [{index, text, stage}]
      said: [],
      memorySaved: null,
      interrupted: false,
      done: false, // its metrics arrived
      t: {}, // first t_ms of each event type
      timeline: null, // metrics.timeline
      metrics: null,
      llm: null,
      events: [], // raw, for the replay
    };
  }

  function emptyForm() {
    return { in_scope: PENDING, call: PENDING, say: PENDING, remember: PENDING };
  }

  function newState() {
    return {
      turn: newTurn(),
      turnEnded: true, // the next partial / transcript starts a new turn
      prevTurn: null, // the turn before the current one (shown again if the current one never reaches the agent)
      core: "idle",
      vad: false,
      voiceSinceTurn: false, // speech seen since the last turn ended (a voice turn, not typed)
      playing: false, // the player is playing agent audio
      vehicle: null, // {state, trip} from vehicle_state
      trip: null,
      record: false,
      scenario: null,
      notice: null, // {text, n, sticky}: sticky stays on screen (main.js's own notices only)
      notices: 0,
      facts: [],
      disclosure: null,
      audioRate: null,
      version: 0, // bumped by every event: the page redraws when it changes
    };
  }

  // --- the four-row form: a tolerant scanner over the growing raw text ---------------------

  function skipWs(s, i) {
    while (i < s.length && " \t\r\n".includes(s[i])) i++;
    return i;
  }

  const ESCAPES = { '"': '"', "\\": "\\", "/": "/", b: "\b", f: "\f", n: "\n", r: "\r", t: "\t" };

  // s[i] is '"'. {done, value, end}; an unfinished string gives its text so far (a half-written
  // escape left out); {bad: true} for an invalid escape.
  function scanString(s, i) {
    let out = "";
    i++;
    while (i < s.length) {
      const c = s[i];
      if (c === '"') return { done: true, value: out, end: i + 1 };
      if (c === "\\") {
        if (i + 1 >= s.length) break;
        const e = s[i + 1];
        if (e === "u") {
          if (i + 6 > s.length) break;
          const hex = s.slice(i + 2, i + 6);
          if (!/^[0-9a-fA-F]{4}$/.test(hex)) return { bad: true };
          out += String.fromCharCode(parseInt(hex, 16));
          i += 6;
          continue;
        }
        if (!(e in ESCAPES)) return { bad: true };
        out += ESCAPES[e];
        i += 2;
        continue;
      }
      out += c;
      i++;
    }
    return { done: false, value: out, end: s.length, string: true };
  }

  // A JSON value at s[i]: {done, value, end}, {done: false} while it is unfinished, {bad: true}.
  function scanValue(s, i) {
    if (i >= s.length) return { done: false };
    const c = s[i];
    if (c === '"') return scanString(s, i);
    if (c === "{" || c === "[") {
      let depth = 0;
      for (let j = i; j < s.length; j++) {
        const d = s[j];
        if (d === '"') {
          const str = scanString(s, j);
          if (str.bad) return str;
          if (!str.done) return { done: false };
          j = str.end - 1;
        } else if (d === "{" || d === "[") {
          depth++;
        } else if (d === "}" || d === "]") {
          depth--;
          if (depth === 0) {
            try {
              return { done: true, value: JSON.parse(s.slice(i, j + 1)), end: j + 1 };
            } catch (err) {
              return { bad: true };
            }
          }
        }
      }
      return { done: false };
    }
    // true / false / null / a number: complete only once a delimiter follows it
    let j = i;
    while (j < s.length && !",}] \t\r\n".includes(s[j])) j++;
    if (j >= s.length) return { done: false };
    try {
      return { done: true, value: JSON.parse(s.slice(i, j)), end: j };
    } catch (err) {
      return { bad: true };
    }
  }

  // The form keys of the model's compact JSON so far: {form, current}.
  function parseForm(raw) {
    const form = emptyForm();
    let current = null;
    let i = skipWs(raw, 0);
    if (raw[i] !== "{") return { form, current: null };
    i++;
    for (;;) {
      i = skipWs(raw, i);
      if (i >= raw.length || raw[i] === "}") break;
      if (raw[i] === ",") {
        i++;
        continue;
      }
      if (raw[i] !== '"') break;
      const key = scanString(raw, i);
      if (!key.done) break;
      i = skipWs(raw, key.end);
      if (i >= raw.length) {
        current = key.value;
        break;
      }
      if (raw[i] !== ":") break;
      i = skipWs(raw, i + 1);
      const v = scanValue(raw, i);
      const known = Object.prototype.hasOwnProperty.call(form, key.value);
      if (v.bad) break;
      if (!v.done) {
        if (v.string && known) form[key.value] = v.value;
        current = key.value;
        break;
      }
      if (known) form[key.value] = v.value;
      i = v.end;
    }
    return { form, current: FORM_KEYS.includes(current) ? current : null };
  }

  // --- events -------------------------------------------------------------------------------

  // The core once a turn is over and the audio has stopped (the user may already be talking again).
  function restingCore(st) {
    if (st.vad) return "listening";
    return st.turn.gate === "held" && st.turn.asked ? "held" : "idle";
  }

  // As the server: a transcript without letters or digits is noise, never an agent turn.
  const WORDY = /[\p{L}\p{N}]/u;
  function wordy(text) {
    return WORDY.test(text || "");
  }

  // The server keeps a held call for one turn only: a reply that is neither yes nor no (the model
  // runs) or a blocked request drops it.
  function dropCarried(turn) {
    if (!turn.carried || turn.answer !== null) return;
    turn.gate = null;
    turn.action = null;
    turn.carried = false;
  }

  // This turn's held call has been asked: the core waits for yes or no, even while the model
  // still writes its (unspoken) say.
  function heldHere(st) {
    const t = st.turn;
    return st.core === "held" && t.gate === "held" && t.pendingHere && t.asked;
  }

  function busyCore(st, want) {
    // thinking never interrupts the voice or a block; a block stays for the rest of the turn
    if (st.core === "blocked" && !st.turnEnded) return;
    if (heldHere(st)) return;
    if (want === "thinking" && st.core === "speaking") return;
    st.core = want;
  }

  function startTurn(st) {
    const prev = st.turn;
    const t = newTurn();
    if (prev.gate === "held" && prev.asked) {
      // the driver's next turn may answer the held call: it stays on screen until the code decides
      t.gate = "held";
      t.carried = true;
      t.action = Object.assign({}, prev.action);
    }
    t.typed = !st.voiceSinceTurn;
    st.prevTurn = prev;
    st.turn = t;
    st.turnEnded = false;
  }

  // A turn opened by speech (its partials) that never reached the agent: no transcript with words,
  // no rules and no metrics will come (noise, too short, or speech the server dropped while the
  // agent was talking). It is closed, and the screen goes back to the turn before it, e.g. the
  // reply that is still playing.
  function closeUnheardTurn(st) {
    if (st.turnEnded || st.turn.rules || st.turn.heardFinal) return;
    st.turnEnded = true;
    if (st.prevTurn) st.turn = st.prevTurn;
    st.prevTurn = null;
  }

  // The Climate tile's line while a call is held: what waits for the driver's yes ("" for a call
  // that is not about the climate, or no held call).
  function heldTileLine(call) {
    const args = (call && call.arguments) || {};
    if (call && call.name === "set_temperature" && typeof args.celsius === "number") {
      return `→ ${args.celsius} °C · waiting for yes`;
    }
    if (call && call.name === "set_fan" && typeof args.level === "number") {
      return args.level === 0 ? "fan off · waiting for yes" : `fan → ${args.level} · waiting for yes`;
    }
    return "";
  }

  // The Trip tile's line while a navigation is held ("" for any other call, or no held call).
  function heldNavLine(call) {
    const dest = call && call.name === "navigate_to" && call.arguments ? call.arguments.destination : null;
    return typeof dest === "string" ? `→ ${dest} · waiting for yes` : "";
  }

  // The notice when the code drops a held call: the driver also hears it, after the reply.
  const DROPPED_NOTICE = {
    set_temperature: "Temperature not changed: no yes heard.",
    set_fan: "Fan not changed: no yes heard.",
    call_contact: "Call not made: no yes heard.",
    navigate_to: "Destination not changed: no yes heard.",
  };

  function notify(st, text, sticky = false) {
    st.notices++;
    st.notice = { text, n: st.notices, sticky };
  }

  // The top bar's note next to the simulated clock: a live trip runs `time_scale` times faster than
  // real time (the demo's `trip_time_scale`). "" for a fixed trip, real time or no trip.
  function timeScaleLabel(trip) {
    if (!trip || trip.fixed || typeof trip.time_scale !== "number" || trip.time_scale === 1) return "";
    return `${+trip.time_scale.toFixed(2)}× time`;
  }

  function passOf(turn, n) {
    let p = turn.passes.find((x) => x.pass === n);
    if (!p) {
      p = {
        pass: n, raw: "", deltas: 0, header_at: null, gen_tokens: null, decode_tps: null,
        t_first: null, t_last: null, t_done: null,
      };
      turn.passes.push(p);
      turn.passes.sort((a, b) => a.pass - b.pass);
    }
    return p;
  }

  function call(ev) {
    return { name: ev.name, arguments: ev.arguments, ok: null, result: null, pass: ev.pass ?? null };
  }

  function applyEvent(st, ev) {
    if (!ev || typeof ev.type !== "string") return st;
    st.version++;
    const kind = ev.type;
    if (kind === "transcript" && !wordy(ev.text)) {
      // noise: no turn and no metrics follow; a turn opened by its partials never reaches the agent
      closeUnheardTurn(st);
      return st;
    }
    if ((kind === "partial" || kind === "transcript") && st.turnEnded && wordy(ev.text)) startTurn(st);
    const turn = st.turn;
    if (!SESSION_EVENTS.has(kind)) turn.events.push(ev);
    if (ev.turn_id && turn.id === null && !turn.done) turn.id = ev.turn_id;
    if (typeof ev.t_ms === "number" && !(kind in turn.t)) turn.t[kind] = ev.t_ms;

    switch (kind) {
      case "audio_format":
        st.audioRate = ev.sample_rate;
        break;
      case "disclosure":
        st.disclosure = ev.text;
        break;
      case "vad":
        st.vad = ev.speech === true;
        if (st.vad) {
          st.voiceSinceTurn = true;
          st.core = "listening";
        }
        break;
      case "listen_timeout": { // speech ended and no turn came of it (too short, nothing heard, dropped)
        if (st.vad) break;
        closeUnheardTurn(st);
        if (st.core === "listening" && (st.turnEnded || !st.turn.rules)) {
          const rest = restingCore(st);
          st.core = rest === "idle" && st.playing ? "speaking" : rest; // the reply may still be playing
        }
        break;
      }
      case "partial":
        turn.heard = ev.text || "";
        turn.heardFinal = false;
        turn.typed = false;
        break;
      case "transcript":
        turn.heard = ev.text || "";
        turn.heardFinal = true;
        break;
      case "rules":
        if (!turn.rules || !turn.rules.hit || ev.hit) turn.rules = { stage: ev.stage, hit: ev.hit || null };
        if (ev.hit) {
          dropCarried(turn);
          st.core = "blocked";
        }
        break;
      case "context":
        turn.context = {
          pass: ev.pass,
          facts: (ev.facts || []).length,
          history_turns: ev.history_turns,
        };
        st.facts = (ev.facts || []).slice();
        dropCarried(turn);
        busyCore(st, "thinking");
        break;
      case "llm_delta": {
        const p = passOf(turn, ev.pass);
        p.raw += ev.text || "";
        p.deltas = typeof ev.i === "number" ? ev.i : p.deltas + 1;
        if (p.t_first === null) p.t_first = ev.t_ms ?? null;
        p.t_last = ev.t_ms ?? p.t_last;
        if (p === turn.passes[turn.passes.length - 1]) {
          const parsed = parseForm(p.raw);
          turn.form = parsed.form;
          turn.formCurrent = parsed.current;
        }
        busyCore(st, "thinking");
        break;
      }
      case "llm_done": {
        const p = passOf(turn, ev.pass);
        p.gen_tokens = ev.gen_tokens ?? null;
        p.decode_tps = ev.decode_tps ?? null;
        p.header_at = ev.header_at ?? null;
        p.t_done = ev.t_ms ?? null;
        if (p === turn.passes[turn.passes.length - 1]) turn.formCurrent = null;
        break;
      }
      case "tool_call":
        turn.action = {
          name: ev.name, arguments: ev.arguments, ok: ev.ok, result: ev.result ?? null, pass: ev.pass ?? null,
        };
        break;
      case "pending_call":
        turn.action = call(ev);
        turn.gate = "held";
        turn.carried = false;
        turn.pendingHere = true;
        turn.asked = false;
        break;
      case "answer":
        turn.answer = ev.answer;
        if (ev.answer === "dropped") {
          // neither yes nor no (or a rule hit): the held call is shown dropped; this turn may still
          // run or hold a call of its own, which then takes the Action panel
          turn.gate = "dropped";
          turn.carried = false;
          turn.dropped = ev.call ? { name: ev.call.name, arguments: ev.call.arguments } : null;
          if (ev.call) turn.action = call(ev.call);
          const text = DROPPED_NOTICE[ev.call && ev.call.name];
          if (text) notify(st, text);
          break;
        }
        turn.gate = ev.answer === "yes" ? "released" : "cancelled";
        if (!turn.action && ev.call) turn.action = call(ev.call);
        break;
      case "sentence": {
        let s = turn.sentences.find((x) => x.index === ev.index);
        if (!s) {
          s = { index: ev.index, text: ev.text, stage: ev.stage };
          turn.sentences.push(s);
          turn.sentences.sort((a, b) => a.index - b.index);
        }
        s.text = ev.text;
        s.stage = ev.stage;
        if (ev.stage === "tts") {
          busyCore(st, "speaking");
        } else if (ev.stage === "sent" && turn.pendingHere && turn.gate === "held") {
          turn.asked = true; // the question reached the driver: the code now waits for yes or no
          st.core = "held";
        }
        break;
      }
      case "say":
        turn.said.push(ev.text);
        break;
      case "memory_saved":
        turn.memorySaved = ev.fact;
        if (ev.fact && !st.facts.includes(ev.fact)) st.facts.push(ev.fact);
        break;
      case "stop_audio":
        turn.interrupted = true;
        break;
      case "metrics":
        turn.done = true;
        turn.timeline = ev.timeline || null;
        turn.metrics = ev.metrics || null;
        turn.llm = ev.llm || null;
        if (ev.input) turn.typed = ev.input === "text";
        // a held call that was never asked, or a carried one this turn did not answer, is dropped
        if (turn.gate === "held" && !(turn.pendingHere && turn.asked)) turn.gate = null;
        st.turnEnded = true;
        st.voiceSinceTurn = false;
        if (!st.playing) st.core = restingCore(st);
        break;
      case "vehicle_state":
        st.vehicle = { state: ev.state, trip: ev.trip ?? null };
        break;
      case "playback":
        st.playing = ev.playing === true;
        if (!st.playing && st.turnEnded && st.core !== "listening") st.core = restingCore(st);
        break;
      case "trip": {
        const trip = Object.assign({}, ev);
        delete trip.type;
        st.trip = trip;
        break;
      }
      case "record":
        st.record = ev.on === true;
        break;
      case "scenario":
        st.scenario = { id: ev.id, state: ev.state, index: ev.index ?? null, of: ev.of ?? null };
        break;
      case "notice":
        notify(st, ev.text, ev.sticky === true);
        break;
      default:
        break;
    }
    return st;
  }

  const api = { PENDING, FORM_KEYS, newState, applyEvent, parseForm, timeScaleLabel, heldTileLine, heldNavLine };
  if (typeof module !== "undefined" && module.exports) module.exports = api; // tests (node)
  root.OvaCockpitState = api;
})(typeof window !== "undefined" ? window : globalThis);
