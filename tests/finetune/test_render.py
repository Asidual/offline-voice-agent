import json

import pytest
from fakes import make_deps

from ova.finetune.render import DialogueTurn, Reply, check_reply, render_dialogue


def R(call=None, say="", in_scope=True, remember=None) -> Reply:
    return Reply(in_scope=in_scope, call=call, say=say, remember=remember)


async def no_pass_two(driver: str, data: dict) -> str:
    raise AssertionError("pass two was not expected")


async def test_action_turn_gives_one_example_with_the_runtime_messages():
    deps = make_deps([])
    reply = R({"name": "set_volume", "arguments": {"level": 6}}, "Volume set to 6.")
    out = await render_dialogue([DialogueTurn("Volume to six, please.", reply)], deps, no_pass_two)
    assert out.problems == []
    [ex] = out.examples
    assert ex.messages[0]["role"] == "system" and "Functions:" in ex.messages[0]["content"]
    assert ex.messages[-1] == {"role": "user", "content": "Volume to six, please."}
    assert ex.target == reply.text()
    assert json.loads(ex.target)["call"] == {"name": "set_volume", "arguments": {"level": 6}}
    assert deps.vehicle.volume == 6


async def test_status_read_asks_pass_two_with_the_real_tool_result():
    deps = make_deps([])
    deps.vehicle.fuel_percent = 37
    seen = []

    async def pass_two(driver: str, data: dict) -> str:
        seen.append((driver, data))
        return "The tank is 37 percent full."

    reply = R({"name": "get_vehicle_status", "arguments": {"field": "fuel_percent"}})
    out = await render_dialogue([DialogueTurn("How much fuel is left?", reply)], deps, pass_two)
    assert out.problems == []
    assert seen == [("How much fuel is left?", {"fuel_percent": 37})]
    first, second = out.examples
    assert (first.pass_n, second.pass_n) == (1, 2)
    assert second.messages[-2] == {"role": "assistant", "content": reply.text()}
    assert second.messages[-1] == {"role": "tool", "content": json.dumps({"fuel_percent": 37})}
    assert json.loads(second.target) == {
        "in_scope": True, "call": None, "say": "The tank is 37 percent full.", "remember": None
    }  # fmt: skip


async def test_history_of_a_later_turn_holds_what_was_spoken():
    deps = make_deps([])
    turns = [
        DialogueTurn("Put on some jazz.", R({"name": "play_media", "arguments": {"query": "jazz"}}, "Playing jazz.")),
        DialogueTurn("Skip this one.", R({"name": "set_media", "arguments": {"action": "next"}}, "Skipping.")),
    ]  # fmt: skip
    out = await render_dialogue(turns, deps, no_pass_two)
    assert out.problems == []
    second = out.examples[1]
    assert second.messages[1] == {"role": "user", "content": "Put on some jazz."}
    stored = json.loads(second.messages[2]["content"])
    assert stored["call"] == {"name": "play_media", "arguments": {"query": "jazz"}}
    assert stored["say"] == "Playing jazz."


async def test_a_yes_to_a_confirmation_makes_no_example_and_runs_the_call():
    deps = make_deps([])
    turns = [
        DialogueTurn("Make it 23 degrees.", R({"name": "set_temperature", "arguments": {"celsius": 23}}, "Setting 23 degrees.")),
        DialogueTurn("Yes.", None),
        DialogueTurn("And the fan off.", R({"name": "set_fan", "arguments": {"level": 0}}, "Turning the fan off.")),
    ]  # fmt: skip
    out = await render_dialogue(turns, deps, no_pass_two)
    assert out.problems == []
    assert [e.turn for e in out.examples] == [0, 2]
    assert deps.vehicle.temperature_c == 23
    asked = json.loads(out.examples[1].messages[2]["content"])
    assert asked["call"]["name"] == "set_temperature" and "?" in asked["say"]
    assert out.transcript[1]["handled_by"] == "confirmation"


async def test_a_fence_refusal_makes_no_example():
    deps = make_deps([])
    turns = [DialogueTurn("Stream a movie on the screen for me.", R(in_scope=False))]
    out = await render_dialogue(turns, deps, no_pass_two)
    assert out.examples == [] and out.problems == []
    assert out.transcript[0]["handled_by"] == "fence"


async def test_model_called_on_a_turn_without_a_reply_is_a_problem():
    deps = make_deps([])
    out = await render_dialogue([DialogueTurn("Turn the fan up a notch.", None)], deps, no_pass_two)
    assert out.problems and "no reply" in out.problems[0]


async def test_a_remembered_preference_reaches_a_later_system_prompt():
    deps = make_deps([])
    turns = [
        DialogueTurn("I always like the volume at 4.", R(say="Noted, volume 4.", remember="Prefers volume 4")),
        DialogueTurn("Volume to my usual.", R({"name": "set_volume", "arguments": {"level": 4}}, "Volume set to 4.")),
    ]  # fmt: skip
    out = await render_dialogue(turns, deps, no_pass_two)
    assert out.problems == []
    assert "- Prefers volume 4" in out.examples[1].messages[0]["content"]


@pytest.mark.parametrize(
    ("reply", "pass_n", "problem"),
    [
        (R(in_scope=False, say="Sorry."), 1, "out of scope"),
        (R({"name": "get_vehicle_status", "arguments": {"field": "fuel_percent"}}, "Let me check."), 1, "result"),
        (R({"name": "set_fan", "arguments": {"level": "high"}}, "Fan up."), 1, "arguments"),
        (R({"name": "open_sunroof", "arguments": {}}, "Opening."), 1, "arguments"),
        (R({"name": "set_volume", "arguments": {"level": 3}}, "Volume 3."), 2, "pass 2"),
        (R(say=""), 1, "empty"),
        (R(say="One. Two. Three."), 1, "sentences"),
        (R(say="**Done**, volume 3."), 1, "plain"),
        (R(say="Done.\nVolume 3."), 1, "plain"),
        (R(say="Noted.", remember="x" * 90), 1, "remember"),
    ],
)
def test_check_reply_flags(reply, pass_n, problem):
    problems = check_reply(reply, pass_n)
    assert problems and problem in problems[0]


@pytest.mark.parametrize(
    "reply",
    [
        R(in_scope=False),
        R({"name": "get_vehicle_status", "arguments": {"field": "range_km"}}),
        R({"name": "set_temperature", "arguments": {"celsius": 35}}, "Setting 35 degrees."),
        R(say="It's 7 degrees outside, so dress warmly."),
        R(say="Noted.", remember="Prefers 21 degrees"),
    ],
)
def test_check_reply_accepts(reply):
    assert check_reply(reply, 1) == []


@pytest.mark.parametrize(
    ("say", "data", "bad"),
    [
        ("We arrive in 24 minutes.", {"eta": "00:24", "minutes_left": 124}, True),
        ("We arrive at 0:24, in 124 minutes.", {"eta": "00:24", "minutes_left": 124}, False),
        ("It is 9:05 now.", {"time": "09:05"}, False),
        ("It's -3 degrees in Courmayeur.", {"place": "Courmayeur", "temp_c": -3}, False),
        ("You have 40 percent and 300 km.", {"fuel_percent": 40}, True),
        ("The tyres are fine.", {"tire_pressure_ok": True}, False),
    ],
)
def test_numbers_problem(say, data, bad):
    from ova.finetune.render import numbers_problem

    assert (numbers_problem(say, data) is not None) == bad


async def test_a_yes_the_car_did_not_recognise_must_repeat_the_call():
    deps = make_deps([])
    temp = {"name": "set_temperature", "arguments": {"celsius": 23}}
    turns = [
        DialogueTurn("Make it 23 degrees.", R(temp, "Setting 23 degrees.")),
        DialogueTurn("Sure, do it.", R(None, "Got it.")),
    ]
    out = await render_dialogue(turns, deps, no_pass_two)
    assert out.problems and "repeat the call" in out.problems[0]
    turns[1] = DialogueTurn("Sure, do it.", R(temp, "Setting 23 degrees."))
    assert (await render_dialogue(turns, make_deps([]), no_pass_two)).problems == []


async def test_a_pass_two_number_not_in_the_result_is_a_problem():
    deps = make_deps([])
    deps.vehicle.fuel_percent = 37

    async def pass_two(driver: str, data: dict) -> str:
        return "The tank is 73 percent full."

    reply = R({"name": "get_vehicle_status", "arguments": {"field": "fuel_percent"}})
    out = await render_dialogue([DialogueTurn("How much fuel is left?", reply)], deps, pass_two)
    assert out.problems and "73" in out.problems[0]


def test_check_reply_flags_a_claimed_save_without_remember():
    assert "claims to remember" in " ".join(check_reply(Reply(True, None, "Noted, I'll remember that.", None), 1))
    assert check_reply(Reply(True, None, "Noted, I'll remember that.", "likes 22 degrees"), 1) == []
