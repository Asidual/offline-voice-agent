"""Replay a written dialogue through the real agent turn, recording what the model would be asked.

The writer supplies, per driver line, the reply it intends (`Reply`). A scripted LLM returns that reply
whenever `run_agent_turn` asks the model, and records the exact `messages` it was given: the system prompt,
the remembered history and facts, the pass-2 tool message. Fences, the confirmation flow, memory and tool
execution are the production code, so each `Example` is what the model sees at runtime. A pass-2 reply (after
a `[returns a result]` call) comes from `pass_two(driver_line, tool_result)` at replay time.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field

import numpy as np

from ova.agent.confirm import normalise_answer
from ova.agent.vehicle import FUNCTIONS, validate_arguments
from ova.engines.llm import LLMDone, TextDelta
from ova.pipeline.turn import AgentDeps, run_agent_turn
from ova.trace import TurnTrace

PassTwo = Callable[[str, dict], Awaitable[str]]

MAX_SAY_CHARS = 220
MAX_REMEMBER_CHARS = 80
_NEEDS_RESULT = {f.name for f in FUNCTIONS if f.needs_result}
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_NOT_PLAIN = re.compile(r"[*#`\n\r\t]|^\s*[-•]\s")
_NUMBER = re.compile(r"-?\d+(?::\d{2})?")
# A reply that says it saved something: only true when `remember` is set (live session 2026-12-08: "Noted.").
_CLAIMS_SAVE = re.compile(r"\b(noted|i('ve| have) saved|saved (that|it)|i('ll| will) remember|remembered)\b")
# First words of the car's yes phrases: a line starting with one, not recognised as a whole-line yes, still
# answers the question, so the reply must repeat the call (the runtime then asks again) instead of claiming it.
_YES_START = {"yes", "yeah", "yep", "yup", "sure", "ok", "okay", "go", "do", "si", "sì", "certo", "va", "procedi"}


def _number_key(token: str) -> str:
    if ":" in token:
        h, m = token.split(":")
        return f"{int(h):02d}:{m}"
    return str(int(token))


def numbers_problem(say: str, data: dict) -> str | None:
    """A number or time in a pass-2 answer that is not in the tool result (None: every number is there)."""
    allowed = {_number_key(m) for v in data.values() for m in _NUMBER.findall(str(v))}
    wrong = [m for m in _NUMBER.findall(say) if _number_key(m) not in allowed]
    return f"say has numbers not in the result: {', '.join(wrong)}" if wrong else None


@dataclass(frozen=True)
class Reply:
    in_scope: bool
    call: dict | None  # {"name": ..., "arguments": {...}}
    say: str
    remember: str | None

    def text(self) -> str:
        """The compact JSON the grammar produces (keys in grammar order)."""
        call = None if self.call is None else {"name": self.call["name"], "arguments": self.call["arguments"]}
        out = {"in_scope": self.in_scope, "call": call, "say": self.say, "remember": self.remember}
        return json.dumps(out, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class DialogueTurn:
    driver: str
    reply: Reply | None  # None: the writer expects no model call (e.g. a yes to a confirmation)


@dataclass
class Example:
    turn: int
    pass_n: int
    messages: list[dict]
    target: str


@dataclass
class Rendered:
    examples: list[Example] = field(default_factory=list)
    transcript: list[dict] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def check_reply(reply: Reply, pass_n: int) -> list[str]:
    """The output rules of the system prompt, checked deterministically. Empty list: the reply is fine."""
    problems: list[str] = []
    if not reply.in_scope:
        if reply.call is not None or reply.say or reply.remember is not None:
            problems.append("out of scope: call, say and remember must be null / empty")
        return problems
    if pass_n == 2 and reply.call is not None:
        problems.append("pass 2 must not call a function")
    if pass_n == 2 and "?" in reply.say:
        problems.append("pass 2 answers; it never asks a question")
    if reply.call is not None:
        name, args = reply.call.get("name"), reply.call.get("arguments")
        error = validate_arguments(name, args) if isinstance(args, dict) else "bad_arguments"
        if error in ("unknown_function", "bad_arguments"):
            problems.append(f"call {name}: bad arguments ({error})")
        if pass_n == 1 and name in _NEEDS_RESULT and reply.say:
            problems.append(f"call {name} returns a result: say must be empty in pass 1")
    needs_say = pass_n == 2 or reply.call is None or reply.call.get("name") not in _NEEDS_RESULT
    if needs_say and not reply.say.strip():
        problems.append("say is empty")
    if reply.say:
        if _NOT_PLAIN.search(reply.say):
            problems.append("say is not plain spoken text")
        if len([s for s in _SENTENCE_END.split(reply.say.strip()) if s]) > 2:
            problems.append("say has more than two sentences")
        if len(reply.say) > MAX_SAY_CHARS:
            problems.append(f"say is longer than {MAX_SAY_CHARS} characters")
    if reply.remember is None and _CLAIMS_SAVE.search(reply.say.casefold()):
        problems.append("claims to remember without remember")
    if reply.remember is not None and (len(reply.remember) > MAX_REMEMBER_CHARS or not reply.remember.strip()):
        problems.append(f"remember must be a short fact (1-{MAX_REMEMBER_CHARS} characters)")
    return problems


def _first_word(text: str) -> str:
    words = normalise_answer(text).split()
    return words[0] if words else ""


class _SilentSink:
    async def send_audio(self, samples: np.ndarray, sample_rate: int) -> None:
        return None

    async def send_event(self, event: dict) -> None:
        return None


class _NoReply(RuntimeError):
    pass


class _ScriptedLLM:
    def __init__(self, pass_two: PassTwo) -> None:
        self._pass_two = pass_two
        self.examples: list[Example] = []
        self.problems: list[str] = []
        self.index = 0
        self.turn: DialogueTurn | None = None
        self.tool_result: dict | None = None
        self.after_question = False  # the car asked for a confirmation just before this line

    def begin(self, index: int, turn: DialogueTurn, after_question: bool) -> None:
        self.index, self.turn, self.tool_result = index, turn, None
        self.after_question = after_question

    async def stream(self, messages: list[dict], grammar: str) -> AsyncIterator[TextDelta | LLMDone]:
        assert self.turn is not None
        if messages[-1]["role"] == "tool":
            pass_n = 2
            self.tool_result = json.loads(messages[-1]["content"])
            reply = Reply(True, None, (await self._pass_two(self.turn.driver, self.tool_result)).strip(), None)
        else:
            pass_n = 1
            if self.turn.reply is None:
                self.problems.append(f"turn {self.index}: the model is asked but the dialogue has no reply")
                raise _NoReply(self.turn.driver)
            reply = self.turn.reply
        problems = check_reply(reply, pass_n)
        if pass_n == 2 and (wrong := numbers_problem(reply.say, self.tool_result or {})):
            problems.append(wrong)
        if pass_n == 1 and self.after_question and reply.call is None and _first_word(self.turn.driver) in _YES_START:
            problems.append("a yes the car did not recognise: the reply must repeat the call it confirms")
        self.problems += [f"turn {self.index} pass {pass_n}: {p}" for p in problems]
        text = reply.text()
        self.examples.append(Example(self.index, pass_n, copy.deepcopy(messages), text))
        yield TextDelta(text)
        yield LLMDone(prompt_tokens=None, gen_tokens=None, prefill_tps=None, decode_tps=None)


async def render_dialogue(turns: list[DialogueTurn], deps: AgentDeps, pass_two: PassTwo) -> Rendered:
    """Run every driver line through `run_agent_turn` with `deps` (its LLM is replaced by the script).
    Stops at the first problem; `Rendered.problems` empty means every example is usable."""
    llm = _ScriptedLLM(pass_two)
    deps.llm = llm
    deps.first_token_budget_ms = 10**9  # no latency filler: the writer is slow, the runtime is not
    sink = _SilentSink()
    out = Rendered()
    for i, turn in enumerate(turns):
        llm.begin(i, turn, after_question=deps.pending is not None and deps.pending_asked)
        before = len(llm.examples)
        trace = TurnTrace(f"turn-{i}", "finetune", "text")
        result = await run_agent_turn(deps, turn.driver, sink, trace)
        values = trace.values
        if "fence_rule" in values:
            handled_by = "fence"
        elif values.get("confirmation") in ("confirmed", "cancelled"):
            handled_by = "confirmation"
        elif len(llm.examples) > before:
            handled_by = "model"
        else:
            handled_by = "other"
        out.transcript.append({
            "driver": turn.driver,
            "handled_by": handled_by,
            "replies": [json.loads(e.target) for e in llm.examples[before:]],
            "tool_result": llm.tool_result,
            "spoken": " ".join(result.spoken),
        })  # fmt: skip
        if llm.problems:
            break
        if "error" in values:
            llm.problems.append(f"turn {i}: the agent turn failed ({values['error']})")
            break
    out.examples, out.problems = llm.examples, llm.problems
    return out
