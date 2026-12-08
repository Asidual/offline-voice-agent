// Draws the cockpit's panels, caption, chips, top bar, tiles, timeline (lanes from timeline.js),
// toast and the buttons that follow the state (scenario strip, Replay, Drive again) from the
// state of state.js.
// Everything shown comes from the running session's events; nothing is scripted or invented.
// render() writes to the DOM only where the text changed (it runs at most once per frame).

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" })[c]);
// Line breaks only at JSON structure (after a comma, inside an opening object), never inside a name.
export const brk = (h) => h.replace(/,/g, ",<wbr>").replace(/:\{/g, ":{<wbr>");

const STATE_TEXT = {
  idle: "Ready", listening: "Listening", thinking: "Thinking", speaking: "Speaking",
  held: "Waiting for your yes or no", blocked: "Blocked by a rule",
};
const CURSOR = '<span class="cursor"></span>';
const CHANGED_MS = 4000;
const TOAST_MS = 5000;

const shown = new Map(); // element id -> the html / text it shows
const tileSeen = new Map(); // tile id -> its last value, to light it when it changes

function html(id, value) {
  if (shown.get(id) === value) return;
  shown.set(id, value);
  $(id).innerHTML = value;
}

function text(id, value) {
  if (shown.get(id) === "t:" + value) return;
  shown.set(id, "t:" + value);
  $(id).textContent = value;
}

function cls(id, value) {
  if (shown.get("c:" + id) === value) return;
  shown.set("c:" + id, value);
  $(id).className = value;
}

function prop(id, name, value) {
  if (shown.get(`p:${id}:${name}`) === value) return;
  shown.set(`p:${id}:${name}`, value);
  $(id)[name] = value;
}

function ms(t) {
  return typeof t === "number" ? `${Math.round(t)} ms` : "";
}

function fmtArgs(args) {
  if (!args || typeof args !== "object") return "";
  return Object.entries(args).map(([k, v]) => `${k}: ${JSON.stringify(v)}`).join(", ");
}

function fmtResult(result) {
  if (result === null || result === undefined) return "";
  if (typeof result !== "object") return String(result);
  return Object.entries(result)
    .map(([k, v]) => `${k.replace(/_/g, " ")}: ${typeof v === "object" ? JSON.stringify(v) : v}`)
    .join(", ");
}

// --- left: heard, rules or the driver's answer ----------------------------------------------

function renderHeard(turn) {
  const typed = turn.typed && !!turn.heard;
  text("heard-title", typed ? "What you typed" : "What I heard");
  $("heard-owner").hidden = typed;
  if (!turn.heard) {
    html("heard", "&nbsp;");
  } else {
    html("heard", `<span class="${turn.heardFinal ? "heard-final" : "partial"}">${esc(turn.heard)}</span>`);
  }
  const asr = turn.timeline && turn.timeline.asr_final;
  text("ms-heard", typeof asr === "number" ? `transcript at ${Math.round(asr)} ms` : "");
  cls("p-heard", "panel" + (turn.heard ? " on" : "") + (turn.heard && !turn.heardFinal ? " live" : ""));
}

// A yes or a no the code recognised; "dropped" is neither (the model runs, or a rule blocked it).
const recognised = (turn) => turn.answer === "yes" || turn.answer === "no";

function renderRules(turn) {
  const answering = recognised(turn) || turn.carried;
  text("rules-title", answering && !(turn.rules && turn.rules.hit) ? "Your answer" : "Safety rules");
  let body = "&nbsp;";
  let state = "panel";
  if (turn.rules && turn.rules.hit) {
    const { rule, kind } = turn.rules.hit;
    const when = turn.rules.stage === "post" ? "checked on the reply before it was spoken" : "checked before the model";
    body = `<div class="verdict no"><span class="mark">Blocked</span><span>kind: ${esc(kind)}</span></div>` +
      `<div class="rule">rule: ${esc(rule)}</div><div class="note">${when}</div>`;
    state = "panel on live blocked";
  } else if (recognised(turn)) {
    const yes = turn.answer === "yes";
    body = `<div class="verdict"><span class="mark">${yes ? "Yes" : "No"}</span>` +
      `<span>matched the fixed list of ${yes ? "yes" : "no"} words</span></div>`;
    state = "panel on";
  } else if (turn.rules) {
    body = '<div class="verdict"><span class="mark">Allowed</span><span>no rule matched</span></div>';
    state = "panel on";
  }
  html("rules", body);
  text("ms-rules", turn.rules ? `at ${ms(turn.t.rules)}` : "");
  cls("p-rules", state);
}

// --- right: the decision (the model) and the action (code) -----------------------------------

function sameCall(a, b) {
  return !!(a && b) && a.name === b.name && JSON.stringify(a.arguments) === JSON.stringify(b.arguments);
}

function formValue(key, v, current, P) {
  if (v === P) return current === key ? CURSOR : "";
  if (typeof v === "string") {
    const open = current === key; // still being written: no closing quote yet
    return brk(esc(JSON.stringify(v).slice(0, open ? -1 : undefined))) + (open ? CURSOR : "");
  }
  return brk(esc(JSON.stringify(v)));
}

function decisionText(turn, P) {
  const f = turn.form;
  if (turn.rules && turn.rules.hit && turn.rules.stage === "pre") return "Skipped: the model was not called";
  if (recognised(turn) && !turn.passes.length) return "Model not called: code handles the answer";
  if (!turn.passes.length) return turn.context ? "Reading the request…" : "";
  if (f.in_scope === P || f.call === P) return turn.passes.length > 1 ? "Second pass: answering with the result…" : "Choosing…";
  if (f.in_scope === false) return "Out of scope: a fixed line answers";
  if (turn.passes.length > 1) return "Second pass: answer with the result";
  if (f.call && typeof f.call === "object") {
    return turn.gate ? `Call ${f.call.name}, after a yes` : `Call ${f.call.name}`;
  }
  return "No action: answer directly";
}

// The point of streaming the JSON: the call is complete (and running) long before the reply is.
function stampText(turn) {
  const p1 = turn.passes[0];
  const last = turn.passes[turn.passes.length - 1];
  const fromModel = turn.pendingHere || (turn.action && turn.action.pass === 1);
  if (!p1 || p1.header_at === null || !fromModel || last.t_done === null) return "";
  const of = p1.gen_tokens ?? p1.deltas;
  // nothing runs before the driver's yes
  if (turn.pendingHere) return `Call complete at token ${p1.header_at} of ${of}: the call is held for a yes.`;
  const start = turn.t.tool_call;
  if (typeof start !== "number" || typeof last.t_done !== "number") return `Call complete at token ${p1.header_at} of ${of}.`;
  const before = Math.round(last.t_done - start);
  return `Call complete at token ${p1.header_at} of ${of}: the action starts ${before} ms before the reply is finished.`;
}

function renderDecision(turn, P) {
  const blockedPre = turn.rules && turn.rules.hit && turn.rules.stage === "pre";
  const notCalled = !turn.passes.length && (blockedPre || recognised(turn));
  html("decide", esc(decisionText(turn, P)) || "&nbsp;");
  const c = turn.context;
  text("using", c ? `using: ${c.facts} fact${c.facts === 1 ? "" : "s"}, ${c.history_turns} past turn${c.history_turns === 1 ? "" : "s"}` : "");
  const keys = ["in_scope", "call", "say", "remember"];
  for (const k of keys) {
    const v = turn.passes.length ? turn.form[k] : P;
    html("f-" + k, formValue(k, v, turn.formCurrent, P));
  }
  const locked = turn.passes.length === 1 && turn.form.call && turn.form.call !== P && typeof turn.form.call === "object";
  cls("f-call", "v call row-call" + (locked ? " locked" : ""));
  // pass 1 of a look-up: what it asked for and what came back
  let pass1 = "";
  if (turn.passes.length > 1 && turn.action) {
    const r = turn.action.ok ? fmtResult(turn.action.result) : "failed";
    pass1 = `pass 1: ${turn.action.name} → ${r}`;
  }
  text("pass1", pass1.length > 120 ? pass1.slice(0, 119) + "…" : pass1);
  text("stamp", stampText(turn));
  let label = "";
  if (notCalled) label = "0 tokens";
  else if (turn.passes.length) {
    const toks = turn.passes.reduce((n, p) => n + (p.gen_tokens ?? p.deltas), 0);
    const first = turn.passes[0].t_first;
    label = `${turn.passes.length > 1 ? "2 passes, " : ""}${toks} tokens` + (typeof first === "number" ? `, first at ${Math.round(first)} ms` : "");
  }
  text("ms-decide", label);
  const writing = turn.passes.length && turn.passes[turn.passes.length - 1].t_done === null;
  cls("p-decide", "panel" + (notCalled ? " on dim" : turn.passes.length || turn.context ? " on" : "") + (writing ? " live" : ""));
}

// The held call this turn dropped, when the turn then ran or held a call of its own (shown apart
// from that call); null when the dropped call is the panel's only action, or nothing was dropped.
function droppedBefore(turn) {
  const a = turn.action;
  return turn.dropped && a && !(sameCall(a, turn.dropped) && a.ok === null) ? turn.dropped : null;
}

export function actTitle(turn) {
  const a = turn.action;
  if (!a) return turn.memorySaved ? "Memory" : "Action";
  if (turn.dropped) return "Action"; // a dropped call is never a look-up: one neutral title for both
  if (a.name === "get_vehicle_status") {
    const field = a.arguments && a.arguments.field;
    return typeof field === "string" && field.startsWith("trip_") ? "Looked up in the trip" : "Looked up in the car";
  }
  return "Action";
}

const DROPPED_CHIP = '<span class="chip dropped">Dropped by code: no yes heard</span>';

function renderAction(turn) {
  text("act-title", actTitle(turn));
  const a = turn.action;
  let body = "&nbsp;";
  let state = "panel";
  if (a) {
    const before = droppedBefore(turn);
    body = before ? `<div class="note">${esc(before.name)}(${esc(fmtArgs(before.arguments))})</div>${DROPPED_CHIP}` : "";
    body += `<div class="fn">${esc(a.name)}(${esc(fmtArgs(a.arguments))})</div>`;
    if (a.ok === true) body += `<div class="result num">${esc(fmtResult(a.result)) || "Done"}</div>`;
    else if (a.ok === false) body += `<div class="result err">Failed: ${esc((a.result && a.result.error) || "error")}</div>`;
    else if (!turn.gate) body += '<div class="note">Not run</div>';
    if (turn.gate === "held") body += '<span class="chip held">Held: waiting for yes or no</span>';
    else if (turn.gate === "released") body += '<span class="chip released">Released by code: the model was not called</span>';
    else if (turn.gate === "cancelled") body += '<span class="chip cancelled">Cancelled by code</span>';
    else if (turn.gate === "dropped" && !before) body += DROPPED_CHIP;
    state = "panel on" + (turn.gate === "held" ? " held" : turn.gate === "released" ? " released" : "");
    if (a.pass === 1 && !turn.done && turn.gate === null) state += " live";
  } else if (turn.memorySaved) {
    body = `<div class="fn">remember</div><div class="note">“${esc(turn.memorySaved)}”, kept in the memory for facts</div>`;
    state = "panel on live";
  } else if (turn.rules && turn.rules.hit && turn.rules.stage === "pre") {
    body = "Skipped";
    state = "panel dim";
  }
  if (a && turn.memorySaved) body += `<div class="note">Also remembered: “${esc(turn.memorySaved)}”</div>`;
  html("act", body);
  const t = turn.t.tool_call ?? turn.t.pending_call ?? turn.t.answer ?? turn.t.memory_saved;
  text("ms-act", a || turn.memorySaved ? (typeof t === "number" ? `at ${ms(t)}` : "") : "");
  cls("p-act", state);
}

// --- centre: state chip, caption, sentence chips ---------------------------------------------

function renderCentre(st) {
  const s = $("state");
  if (s.dataset.s !== st.core) s.dataset.s = st.core;
  text("state", STATE_TEXT[st.core] || st.core);
  const turn = st.turn;
  let cap = "";
  if (turn.sentences.length) {
    cap = turn.sentences
      .map((x) => `<span class="${x.stage === "sent" ? "spoken" : "unspoken"}">${esc(x.text)}</span>`)
      .join(" ");
  } else if (turn.heard) {
    cap = `<span class="user">${esc(turn.heard)}</span>`;
  }
  html("caption", cap);
  html(
    "sentences",
    turn.sentences
      .map((x) => `<span class="sent" data-s="${x.stage === "sent" ? "play" : "synth"}">Sentence ${x.index + 1}: ${x.stage === "sent" ? "sent" : "voice"}</span>`)
      .join(""),
  );
}

// --- top bar: trip line, clock (with its time scale), record ------------------------------------

function renderTrip(st, scenery) {
  const trip = st.trip;
  text("v-clock", trip && trip.clock ? trip.clock : "");
  text("v-timescale", globalThis.OvaCockpitState.timeScaleLabel(trip)); // e.g. "8× time"
  const on = !!(trip && trip.to);
  cls("trip", "trip" + (on ? "" : " none"));
  text("trip-from", trip && trip.from ? trip.from : "");
  if (!on) {
    text("trip-left", "No destination");
    shown.delete("trip-stops");
    $("trip-stops").replaceChildren();
    return;
  }
  const total = trip.km_total || 0;
  const done = Math.min(trip.km_done || 0, total);
  const left = Math.max(0, total - done);
  const pct = total > 0 ? (done / total) * 100 : 0;
  $("trip-done").style.width = pct + "%";
  $("trip-car").style.left = pct + "%";
  const onRoute = typeof trip.position_km === "number" && trip.heading;
  text("trip-left", left > 0 ? `${onRoute ? "" : "to "}${trip.to}, ${left} km` : `Arrived in ${trip.to}`);
  // Stops as [place, percent]. Positions go through element.style: the CSP refuses style attributes.
  const stops = [[null, 0], [null, 100]];
  if (onRoute && scenery && Array.isArray(scenery.towns) && total > 0) {
    const dir = trip.heading === "south" ? -1 : 1;
    const fromKm = trip.position_km - dir * done;
    for (const town of scenery.towns) {
      const along = (town.km - fromKm) * dir;
      if (along > 0 && along < total) stops.push([String(town.place), (along / total) * 100]);
    }
  }
  const key = JSON.stringify(stops);
  if (shown.get("trip-stops") === key) return;
  shown.set("trip-stops", key);
  const box = $("trip-stops");
  box.replaceChildren();
  for (const [place, at] of stops) {
    const dot = document.createElement("div");
    dot.className = "stop";
    dot.style.left = at + "%";
    box.appendChild(dot);
    if (place) {
      const label = document.createElement("span");
      label.className = "lbl";
      label.style.left = at + "%";
      label.textContent = place;
      box.appendChild(label);
    }
  }
}

function renderRecord(st) {
  const b = $("record");
  const on = String(st.record);
  if (b.getAttribute("aria-pressed") !== on) b.setAttribute("aria-pressed", on);
  text("record", st.record ? "Recording" : "Record off");
}

// --- tiles ---------------------------------------------------------------------------------------

function tile(id, emId, value, note) {
  const prev = tileSeen.get(id);
  tileSeen.set(id, value);
  if (prev === undefined || prev === value) return;
  const t = $(id);
  t.classList.add("changed");
  if (emId) text(emId, note);
  clearTimeout(t._changed);
  t._changed = setTimeout(() => {
    t.classList.remove("changed");
    if (emId) text(emId, "");
  }, CHANGED_MS);
}

function renderTiles(st) {
  const v = st.vehicle && st.vehicle.state;
  const trip = st.trip;
  if (v) {
    html("v-temp", `${esc(v.temperature_c)} <small>°C</small>`);
    tile("t-climate", "e-climate", v.temperature_c, "changed");
  }
  // a held climate call: what waits for the driver's yes, in the held style
  const hold = st.turn.gate === "held" ? globalThis.OvaCockpitState.heldTileLine(st.turn.action) : "";
  text("v-hold", hold);
  $("t-climate").classList.toggle("held", !!hold); // classList: `tile()` also sets "changed" on it
  if (v) {
    html("v-range", `${esc(v.range_km)} <small>km</small>`);
  }
  const moving = trip && trip.to && trip.km_done < trip.km_total;
  html("v-speed", moving ? `${esc(trip.speed_kmh)} <small>km/h</small>` : "–");
  if (trip && trip.to) {
    const left = Math.max(0, (trip.km_total || 0) - (trip.km_done || 0));
    text("nav-title", `To ${trip.to}`);
    text("v-nav", left > 0 ? `${left} km` : "Arrived");
    text("v-eta", left > 0 && trip.eta ? trip.eta : "");
  } else {
    text("nav-title", "Trip");
    text("v-nav", "No destination");
    text("v-eta", "");
  }
  // a held navigation: the destination that waits for the driver's yes, in the held style
  const navHold = st.turn.gate === "held" ? globalThis.OvaCockpitState.heldNavLine(st.turn.action) : "";
  text("v-nav-hold", navHold);
  $("t-nav").classList.toggle("held", !!navHold);
  // a look-up lights the tile it read
  const a = st.turn.action;
  const key = a && a.ok && a.name === "get_vehicle_status" ? `${st.turn.id}:${a.arguments && a.arguments.field}` : null;
  if (key) {
    const field = String(a.arguments && a.arguments.field);
    if (field.startsWith("trip_")) tile("t-nav", "e-nav", key, "read");
    else if (/range|fuel/.test(field)) tile("t-range", "e-range", key, "read");
  }
  const facts = st.facts;
  if (facts.length) {
    const last = st.turn.memorySaved || facts[facts.length - 1];
    text("v-memory", last);
    $("v-memory").title = facts.join("\n");
  }
  tile("t-memory", "e-memory", facts.length, "saved");
}

// A notice shows for a few seconds; a sticky one (the connection closed) stays.
let toastN = 0;
let toastTimer = null;
function renderToast(st) {
  const n = st.notice ? st.notice.n : 0;
  if (n === toastN) return;
  toastN = n;
  clearTimeout(toastTimer);
  text("toast", st.notice ? st.notice.text : "");
  if (st.notice && !st.notice.sticky) toastTimer = setTimeout(() => text("toast", ""), TOAST_MS);
}

// --- the five-lane timeline (timeline.js) ------------------------------------------------------

const LABEL_PAD_PX = 24; // a label's margin from the bars, in px
const TRACK = { asr: "l-asr", rules: "l-rules", model: "l-model", action: "l-act", voice: "l-tts" };
const BAR_CLASS = {
  asr: "asr", code: "code", block: "code block", held: "code held", pass1: "model", pass2: "model p2", tts: "tts",
};

function tickStep(axis) {
  if (axis <= 1000) return 200;
  if (axis <= 4000) return 500;
  return axis <= 10000 ? 1000 : 5000;
}

// Positions go through element.style: the CSP refuses style attributes.
function renderTimeline(turn) {
  const T = globalThis.OvaTimeline;
  const lanes = T.lanes(turn);
  const axis = T.axisMs(turn);
  const key = JSON.stringify([axis, lanes]);
  if (shown.get("timeline") === key) return;
  const trackW = $("l-tts").clientWidth; // 0 while Internals hides the timeline
  shown.set("timeline", trackW > 0 ? key : null); // hidden: placed again once it shows
  const pct = (ms) => Math.max(0, Math.min(100, (ms / axis) * 100));
  for (const l of lanes) {
    const track = $(TRACK[l.lane]);
    track.replaceChildren();
    for (const b of l.bars) {
      const el = document.createElement("div");
      el.className = "bar " + (BAR_CLASS[b.kind] || "code");
      el.style.left = pct(b.from) + "%";
      el.style.width = Math.max(0.4, pct(b.to) - pct(b.from)) + "%";
      track.appendChild(el);
    }
    if (!l.label) continue;
    const lab = document.createElement("span");
    lab.textContent = l.label;
    lab.className = "lab num";
    track.appendChild(lab); // measured in its own font before it is placed
    const room = trackW > 0 ? ((lab.offsetWidth + LABEL_PAD_PX) / trackW) * 100 : T.LABEL_ROOM;
    const place = T.labelPlacement(l.bars, axis, room);
    if (place.mode === "note") {
      lab.className = "none";
    } else if (place.mode === "after") {
      lab.style.left = `calc(${place.at}% + 0.9rem)`; // clear of a bar's minimum width
    } else if (place.mode === "before") {
      lab.style.right = `calc(${100 - place.at}% + 0.4rem)`;
    } else if (place.mode === "inside") {
      lab.className = "lab num in"; // dark text inside a bar wide enough to hold it
      lab.style.left = `calc(${place.at}% + 0.4rem)`;
    } else if (place.mode === "gap") {
      lab.style.left = `calc(${place.at}% + 0.9rem)`;
    } else {
      lab.className = "lab num end"; // no room anywhere: at the track's end, on an opaque chip
      lab.style.right = "0";
    }
  }
  const ax = $("axis");
  ax.replaceChildren();
  const step = tickStep(axis);
  for (let t = 0; t <= axis; t += step) {
    const tick = document.createElement("span");
    tick.className = "num";
    tick.style.left = pct(t) + "%";
    tick.textContent = String(t);
    ax.appendChild(tick);
  }
}

// --- the scenario strip and the buttons that follow the state ---------------------------------

function running(st) {
  return !!(st.scenario && (st.scenario.state === "started" || st.scenario.state === "turn"));
}

function renderControls(st, view) {
  const run = running(st);
  for (const b of document.querySelectorAll("#stories [data-id]")) {
    const on = String(run && st.scenario.id === b.dataset.id);
    if (b.getAttribute("aria-pressed") !== on) b.setAttribute("aria-pressed", on);
  }
  prop("scen-stop", "hidden", !run);
  if (run) {
    const { id, index, of } = st.scenario;
    text("scen-stop", typeof index === "number" && of > 1 ? `Stop ${id} (turn ${index + 1} of ${of})` : `Stop ${id}`);
  }
  const trip = st.trip;
  prop("drive-again", "hidden", !(trip && trip.to === null && !trip.fixed) || run); // the live trip arrived
  const replaying = !!view.replaying;
  prop("replay", "disabled", !replaying && !(st.turn.done && st.turn.events.length > 0));
  if (shown.get("replaying") !== replaying) {
    shown.set("replaying", replaying);
    $("replay").setAttribute("aria-pressed", String(replaying));
    document.body.classList.toggle("replaying", replaying);
  }
  text("replay", replaying ? "Stop replay" : "Replay last turn");
}

/** Draw everything from `st`. `view`: {scenery (from /api/scenery), replaying}. */
export function render(st, view = {}) {
  const P = globalThis.OvaCockpitState.PENDING;
  const turn = st.turn;
  renderHeard(turn);
  renderRules(turn);
  renderDecision(turn, P);
  renderAction(turn);
  renderCentre(st);
  renderTrip(st, view.scenery);
  renderRecord(st);
  renderTiles(st);
  renderToast(st);
  renderTimeline(turn);
  renderControls(st, view);
}
