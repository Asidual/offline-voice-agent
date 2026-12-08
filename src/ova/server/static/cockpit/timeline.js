// The cockpit's five-lane timeline and the replay schedule, from a turn of state.js. No DOM here:
// tests run it in node (tests/server/test_cockpit_js.py); panels.js draws the lanes.
//
// Every time is in ms from the turn's origin (VAD end of turn, or the typed text), as the events'
// `t_ms` and `metrics.timeline` (ova.trace.turn_timeline). While the turn runs, the bars come from
// the events' `t_ms`; once `metrics` arrives, its timeline is the reference wherever it has the
// point (the trace's own clock), and the events fill in what it does not carry (the rules checks,
// the end of each model pass, the later sentences).
"use strict";

(function (root) {
  const LANES = ["asr", "rules", "model", "action", "voice"];
  const AXIS_STEPS = [1000, 2000, 4000, 7000, 10000];
  const AXIS_PAST = 5000; // past the last step: whole steps of this size
  const AXIS_ROOM = 1.1; // the axis is at least the last bar end plus 10 %

  const num = (x) => typeof x === "number" && Number.isFinite(x);
  const r = (x) => Math.round(x);

  // The `t_ms` of the events of `type` (and matching `pred`), in arrival order.
  function times(events, type, pred) {
    const out = [];
    for (const ev of events) {
      if (ev && ev.type === type && num(ev.t_ms) && (!pred || pred(ev))) out.push(ev.t_ms);
    }
    return out;
  }

  function first(events, type, pred) {
    const t = times(events, type, pred);
    return t.length ? t[0] : null;
  }

  function last(events, type, pred) {
    const t = times(events, type, pred);
    return t.length ? t[t.length - 1] : null;
  }

  // The first of the candidates that is a number, or null.
  function pick(...xs) {
    for (const x of xs) if (num(x)) return x;
    return null;
  }

  function bar(from, to, kind) {
    if (!num(from)) return null;
    return { from, to: num(to) ? Math.max(from, to) : from, kind };
  }

  function lane(name, bars, label) {
    return { lane: name, bars: bars.filter(Boolean), label };
  }

  function preBlocked(turn) {
    return !!(turn.rules && turn.rules.hit && turn.rules.stage === "pre");
  }

  function asrLane(turn, tl) {
    if (tl && num(tl.vad_end_of_turn) && num(tl.asr_final)) {
      return lane("asr", [bar(tl.vad_end_of_turn, tl.asr_final, "asr")], `transcript at ${r(tl.asr_final)} ms`);
    }
    const started = !!(turn.heard || (turn.events && turn.events.length));
    const typed = tl ? num(tl.text_injected) : started && turn.typed === true;
    return lane("asr", [], typed ? "typed: no speech recognition" : "");
  }

  // A yes or a no the code recognised ("dropped" is neither: the model runs as usual).
  function recognised(turn) {
    return turn.answer === "yes" || turn.answer === "no";
  }

  function rulesLane(turn, evs) {
    const bars = evs
      .filter((ev) => ev && ev.type === "rules" && num(ev.t_ms))
      .map((ev) => bar(ev.t_ms, ev.t_ms, ev.hit ? "block" : "code"));
    const said = first(evs, "answer");
    if (num(said)) bars.push(bar(said, said, "code"));
    const hit = evs.find((ev) => ev && ev.type === "rules" && ev.hit && num(ev.t_ms));
    let label = "";
    if (hit) label = `${hit.stage === "post" ? "reply blocked" : "blocked"} at ${r(hit.t_ms)} ms`;
    else if (recognised(turn) && num(said)) label = `${turn.answer} recognised at ${r(said)} ms`;
    else if (bars.length) label = `checked at ${r(bars[0].from)} ms`;
    return lane("rules", bars, label);
  }

  function modelLane(turn, tl, evs) {
    // the passes the events saw, and those the trace saw (a replayed or late-joined turn may lack events)
    const passes = (turn.passes || []).slice();
    for (const [n, key] of [[1, "llm_request"], [2, "llm_request_pass2"]]) {
      if (tl && num(tl[key]) && !passes.some((p) => p.pass === n)) {
        passes.push({ pass: n, t_first: null, t_last: null, t_done: null, gen_tokens: null });
      }
    }
    passes.sort((a, b) => a.pass - b.pass);
    if (!passes.length) {
      const over = turn.done || preBlocked(turn) || recognised(turn);
      return lane("model", [], over ? "not called, 0 tokens" : "");
    }
    const twoInTrace = tl && num(tl.llm_request_pass2);
    const bars = passes.map((p) => {
      const n = p.pass;
      const isOne = n === 1;
      const start = pick(
        tl && (isOne ? tl.llm_request : tl.llm_request_pass2),
        first(evs, "context", (ev) => ev.pass === n),
        p.t_first,
      );
      let end = pick(last(evs, "llm_done", (ev) => ev.pass === n), p.t_done);
      if (end === null && tl) {
        // the trace has no end of a pass: up to the next point it has
        end = isOne && twoInTrace
          ? pick(tl.tool_start, tl.llm_request_pass2)
          : pick(tl.first_sentence_ready, tl.llm_first_say_char, tl.llm_first_token);
      }
      if (end === null) end = pick(last(evs, "llm_delta", (ev) => ev.pass === n), p.t_last, start);
      return bar(start, end, isOne ? "pass1" : "pass2");
    });
    const firstToken = pick(tl && tl.llm_first_token, passes[0].t_first);
    let label = passes.length > 1 ? `${passes.length} passes` : `pass ${passes[0].pass}`;
    label += num(firstToken) ? ` · ${r(firstToken)} ms to first token` : " · waiting for the first token";
    if (passes.every((p) => num(p.gen_tokens))) {
      label += ` · ${passes.reduce((s, p) => s + p.gen_tokens, 0)} tokens`;
    }
    return lane("model", bars, label);
  }

  function actionLane(turn, tl, evs) {
    const bars = [];
    let label = "";
    const call = evs.find((ev) => ev && ev.type === "tool_call" && num(ev.t_ms));
    const traced = tl && num(tl.tool_start);
    const held = first(evs, "pending_call");
    if (call || traced) {
      const ran = call || { t_ms: tl.tool_start, ok: true, pass: 1 };
      const from = pick(tl && tl.tool_start, ran.t_ms);
      const to = pick(tl && tl.tool_done, ran.t_ms);
      bars.push(bar(from, to, "code"));
      if (turn.answer === "yes" || ran.pass === null) label = "released by code";
      else if (ran.ok === false) label = "failed";
      else if (tl && num(tl.tool_start) && num(tl.tool_done)) {
        const d = tl.tool_done - tl.tool_start;
        label = `ran in ${d < 1 ? "< 1" : r(d)} ms`;
      } else label = `ran at ${r(ran.t_ms)} ms`;
    } else if (num(held)) {
      bars.push(bar(held, held, "held"));
      label = "held for a yes";
    } else if (turn.answer === "no") {
      const t = first(evs, "answer");
      bars.push(bar(t, t, "code"));
      label = "cancelled by code";
    }
    if (turn.answer === "dropped") { // the held call from the turn before: dropped, then this turn's own
      const t = first(evs, "answer");
      bars.unshift(bar(t, t, "code"));
      // this turn's own call is named, so its label is not read as the dropped call's
      const own = call || evs.find((ev) => ev && ev.type === "pending_call") || turn.action;
      label = label && own && own.name ? `held call dropped · ${own.name} ${label}` : "dropped by code";
    }
    const saved = first(evs, "memory_saved");
    if (num(saved)) {
      bars.push(bar(saved, saved, "code"));
      label = label ? `${label}, fact saved` : "fact saved";
    }
    if (!bars.length) label = preBlocked(turn) ? "skipped" : turn.done ? "no action" : "";
    return lane("action", bars, label);
  }

  function voiceLane(tl, evs) {
    const byIndex = new Map(); // sentence index -> {from, to}
    for (const ev of evs) {
      if (!ev || ev.type !== "sentence" || !num(ev.t_ms)) continue;
      const s = byIndex.get(ev.index) || { from: null, to: null };
      if (ev.stage === "tts" && s.from === null) s.from = ev.t_ms;
      if (ev.stage === "sent") s.to = ev.t_ms;
      byIndex.set(ev.index, s);
    }
    const sentences = [...byIndex.entries()].sort((a, b) => a[0] - b[0]).map(([, s]) => s);
    const bars = sentences.map((s, i) => {
      const from = pick(i === 0 && tl ? tl.tts_start : null, s.from, s.to);
      const to = pick(i === 0 && tl ? tl.first_audio_out : null, s.to, from);
      return bar(from, to, "tts");
    });
    if (!sentences.length && tl && num(tl.tts_start)) {
      bars.push(bar(tl.tts_start, pick(tl.first_audio_out, tl.tts_first_audio), "tts"));
    }
    const audio = pick(tl && tl.first_audio_out, sentences.length ? sentences[0].to : null);
    let label = num(audio) ? `first audio at ${r(audio)} ms` : "";
    if (label && sentences.length > 1) label += `, ${sentences.length} sentences`;
    return lane("voice", bars, label);
  }

  /** The five lanes of `turn` (a turn of state.js): [{lane, bars: [{from, to, kind}], label}]. */
  function lanes(turn) {
    const tl = turn && turn.timeline && typeof turn.timeline === "object" ? turn.timeline : null;
    const evs = (turn && turn.events) || [];
    return [
      asrLane(turn, tl),
      rulesLane(turn, evs),
      modelLane(turn, tl, evs),
      actionLane(turn, tl, evs),
      voiceLane(tl, evs),
    ];
  }

  /** The axis length in ms: the smallest step that is at least the last bar end plus 10 %. */
  function axisMs(turn) {
    let end = 0;
    for (const l of lanes(turn)) for (const b of l.bars) end = Math.max(end, b.to);
    const need = end * AXIS_ROOM;
    for (const step of AXIS_STEPS) if (step >= need) return step;
    return Math.ceil(need / AXIS_PAST) * AXIS_PAST;
  }

  const LABEL_FLIP = 72; // % of the axis: a lane that ends past it cannot have its label after it
  const LABEL_ROOM = 30; // % of the axis a label needs when its width is not known

  /**
   * Where a lane's one label goes, as a percent of the axis: {mode, at}. `labelRoom`: the label's
   * width (with its margin) in % of the track (panels.js measures it; 30 when unknown).
   * "after" the last bar (at its end) while the lane ends before 72 % and the label fits after it;
   * else "before" the first bar
   * (at its start) when there is room; else "inside" the widest bar that holds the label (at its
   * start), or in the widest "gap" between bars (at the gap's start); else at the track's "end"
   * (at 100, right-aligned on an opaque background). "note" when the lane has no bars.
   */
  function labelPlacement(bars, axis, labelRoom = LABEL_ROOM) {
    if (!bars || !bars.length || !(axis > 0)) return { mode: "note", at: 0 };
    const pct = (ms) => Math.max(0, Math.min(100, (ms / axis) * 100));
    const spans = bars.map((b) => [pct(b.from), pct(b.to)]).sort((a, b) => a[0] - b[0]);
    const start = spans[0][0];
    const end = Math.max(...spans.map((s) => s[1]));
    if (end <= Math.min(LABEL_FLIP, 100 - labelRoom)) return { mode: "after", at: end };
    if (start >= labelRoom) return { mode: "before", at: start };
    let wide = null;
    for (const s of spans) if (s[1] - s[0] >= labelRoom && (!wide || s[1] - s[0] > wide[1] - wide[0])) wide = s;
    if (wide) return { mode: "inside", at: wide[0] };
    let gap = null;
    let reach = spans[0][1];
    for (const s of spans.slice(1)) {
      if (s[0] - reach >= labelRoom && (!gap || s[0] - reach > gap[1] - gap[0])) gap = [reach, s[0]];
      reach = Math.max(reach, s[1]);
    }
    if (gap) return { mode: "gap", at: gap[0] };
    return { mode: "end", at: 100 };
  }

  /**
   * When to re-feed each buffered event in a replay slowed down `factor` times: [{at_ms, ev}].
   * An event without `t_ms` keeps the time of the one before it, and no event comes earlier than
   * the one before it (the order is the order they arrived in).
   */
  function replaySchedule(events, factor) {
    let at = 0;
    return (events || []).map((ev) => {
      if (ev && num(ev.t_ms)) at = Math.max(at, ev.t_ms * factor);
      return { at_ms: at, ev };
    });
  }

  const api = { LANES, LABEL_FLIP, LABEL_ROOM, lanes, axisMs, labelPlacement, replaySchedule };
  if (typeof module !== "undefined" && module.exports) module.exports = api; // tests (node)
  root.OvaTimeline = api;
})(typeof window !== "undefined" ? window : globalThis);
