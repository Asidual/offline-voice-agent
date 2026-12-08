import pytest
import yaml
from fakes import FENCES_PATH

from ova.agent.confirm import Confirm, _contact_list, normalise_answer
from ova.agent.grammar import ToolCall


@pytest.fixture(scope="module")
def confirm() -> Confirm:
    return Confirm.from_yaml(FENCES_PATH)


@pytest.mark.parametrize("text, kind", [
    ("Yes.", "yes"), ("Yes please.", "yes"), ("Okay!", "yes"), ("Go ahead.", "yes"), ("Sì.", "yes"),
    ("Va bene.", "yes"), ("Yeah, go ahead.", "yes"), ("That's right.", "yes"),
    ("No.", "no"), ("No thanks.", "no"), ("Cancel.", "no"), ("No grazie.", "no"), ("Don't.", "no"),
    ("No, 21.", "other"), ("Yes, and turn the volume up.", "other"), ("What's the weather like?", "other"),
    ("", "other"),
])  # fmt: skip
def test_classify(confirm, text, kind):
    assert confirm.classify(text) == kind


def test_normalise_answer_strips_punctuation_apostrophes_and_fillers():
    assert normalise_answer("  Um, DON'T, please!  ") == "dont"
    assert normalise_answer("Thank you, no.") == "no"


def test_question_and_done_lines(confirm):
    assert confirm.question(ToolCall("set_temperature", {"celsius": 22})) == (
        "I'll set the temperature to 22 degrees. Shall I go ahead?"
    )
    assert confirm.question(ToolCall("set_fan", {"level": 3})) == "I'll set the fan to level 3. Shall I go ahead?"
    assert confirm.question(ToolCall("set_fan", {"level": 0})) == "I'll turn the fan off. Shall I go ahead?"
    assert confirm.question(ToolCall("call_contact", {"name": "Priya Natarajan"})) == (
        "I'll call Priya Natarajan. Shall I go ahead?"
    )
    assert confirm.done(ToolCall("set_temperature", {"celsius": 22})) == "Done, 22 degrees."
    assert confirm.done(ToolCall("set_fan", {"level": 0})) == "Done, the fan is off."
    assert confirm.done(ToolCall("call_contact", {"name": "Priya Natarajan"})) == "Calling Priya Natarajan."
    assert confirm.line("cancelled") == "OK, I'll leave it."
    assert confirm.who_to_call() == f"Who should I call? I can call {LIST}."


def test_repo_fences_file_loads(confirm):
    assert confirm.gated == {"set_temperature", "set_fan", "call_contact"}


def _write(tmp_path, change) -> object:
    raw = yaml.safe_load(FENCES_PATH.read_text(encoding="utf-8"))
    change(raw["confirm"])
    p = tmp_path / "fences.yaml"
    p.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return p


def test_from_yaml_rejects_missing_line(tmp_path):
    with pytest.raises(ValueError, match="done_call"):
        Confirm.from_yaml(_write(tmp_path, lambda c: c["lines"].pop("done_call")))


def test_from_yaml_rejects_unknown_gated_function(tmp_path):
    with pytest.raises(ValueError, match="open_sunroof"):
        Confirm.from_yaml(_write(tmp_path, lambda c: c["gated"].append("open_sunroof")))


def test_from_yaml_rejects_gated_function_without_lines(tmp_path):
    with pytest.raises(ValueError, match="set_volume"):
        Confirm.from_yaml(_write(tmp_path, lambda c: c["gated"].append("set_volume")))


def test_from_yaml_rejects_unquoted_yaml_booleans(tmp_path):
    p = tmp_path / "fences.yaml"
    text = FENCES_PATH.read_text(encoding="utf-8").replace('  "yes": ["yes",', "  yes: [yes,")
    p.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="list of strings"):
        Confirm.from_yaml(p)


def test_from_yaml_rejects_unknown_template_placeholder(tmp_path):
    def bad(c):
        c["lines"]["confirm_temperature"] = "I'll set it to {celcius} degrees. Shall I go ahead?"
    with pytest.raises(ValueError, match="confirm_temperature"):
        Confirm.from_yaml(_write(tmp_path, bad))


def test_from_yaml_rejects_unknown_who_to_call_placeholder(tmp_path):
    def bad(c):
        c["lines"]["who_to_call"] = "Who should I call? I can call {contact_list}."
    with pytest.raises(ValueError, match="who_to_call"):
        Confirm.from_yaml(_write(tmp_path, bad))


# --- live-session fixes (spec 2026-12-08): a dropped held call is said ------------------------


def test_dropped_lines(confirm):
    assert confirm.dropped(ToolCall("set_temperature", {"celsius": 21})) == "I haven't changed the temperature."
    assert confirm.dropped(ToolCall("set_fan", {"level": 0})) == "I haven't turned the fan off."
    assert confirm.dropped(ToolCall("set_fan", {"level": 3})) == "I haven't changed the fan."
    assert confirm.dropped(ToolCall("call_contact", {"name": "Sam Okafor"})) == "I haven't called Sam Okafor."


def test_from_yaml_rejects_missing_dropped_line(tmp_path):
    with pytest.raises(ValueError, match="dropped_fan"):
        Confirm.from_yaml(_write(tmp_path, lambda c: c["lines"].pop("dropped_fan")))


def test_from_yaml_rejects_bad_placeholder_in_dropped_line(tmp_path):
    def bad(c):
        c["lines"]["dropped_call"] = "I haven't called {contact}."
    with pytest.raises(ValueError, match="dropped_call"):
        Confirm.from_yaml(_write(tmp_path, bad))


# --- final review (I2): the model's copy of a dropped line is recognised ---------------------


@pytest.mark.parametrize("sentence, copy", [
    ("I haven't changed the fan.", True), ("I havent changed the FAN!", True),
    ("I haven't changed the temperature.", True), ("I haven't turned the fan off.", True),
    ("I haven't called Sam Okafor.", True), ("I haven't called anyone.", True),
    ("I haven't called.", False), ("I don't have access to the fan.", False),
    ("I haven't changed the fan speed yet, shall I?", False), ("", False),
])  # fmt: skip
def test_is_dropped_line(confirm, sentence, copy):
    assert confirm.is_dropped_line(sentence) is copy


# --- navigation held for a yes in the live demo (spec 2026-12-08) -----------------------------

NAV = ToolCall("navigate_to", {"destination": "Riva del Garda"})


def test_navigate_lines(confirm):
    assert confirm.question(NAV) == "I'll navigate to Riva del Garda. Shall I go ahead?"
    assert confirm.done(NAV) == "Navigating to Riva del Garda."
    assert confirm.dropped(NAV) == "I haven't changed the destination."
    assert confirm.is_dropped_line("I haven't changed the destination.")


def test_repo_fences_file_does_not_gate_navigation(confirm):
    assert "navigate_to" not in confirm.gated


def test_extra_gated_adds_navigation():
    c = Confirm.from_yaml(FENCES_PATH, extra_gated=("navigate_to",))
    assert c.gated == {"set_temperature", "set_fan", "call_contact", "navigate_to"}


def test_extra_gated_rejects_function_without_lines():
    with pytest.raises(ValueError, match="set_volume"):
        Confirm.from_yaml(FENCES_PATH, extra_gated=("set_volume",))


def test_from_yaml_rejects_missing_navigate_line(tmp_path):
    with pytest.raises(ValueError, match="dropped_navigate"):
        Confirm.from_yaml(_write(tmp_path, lambda c: c["lines"].pop("dropped_navigate")))

LIST = "Alex, Sam, Priya, Home and 8 others"


def test_who_to_call_without_a_name_lists_the_first_four_and_a_count(confirm):
    assert confirm.who_to_call() == f"Who should I call? I can call {LIST}."


def test_who_to_call_names_what_was_asked(confirm):
    assert confirm.who_to_call("Marco") == (
        f"I don't have Marco in your contacts. Who should I call? I can call {LIST}."
    )


@pytest.mark.parametrize("name", [None, "", "   ", "him", "Her", "them", "someone", "x" * 41, 7])
def test_who_to_call_leaves_out_unusable_names(confirm, name):
    assert confirm.who_to_call(name) == f"Who should I call? I can call {LIST}."


def test_who_to_call_speaks_braces_literally(confirm):
    assert confirm.who_to_call("{contacts}").startswith("I don't have {contacts} in your contacts.")


def test_contact_list_shapes():
    assert _contact_list(["Alex Moreno", "Sam Okafor", "Priya Natarajan", "Home"]) == "Alex, Sam, Priya or Home"
    assert _contact_list(["A B", "C D", "E F", "Home", "Office"]) == "A, C, E, Home and 1 other"


def test_from_yaml_rejects_unknown_unknown_contact_placeholder(tmp_path):
    def bad(c):
        c["lines"]["unknown_contact"] = "I don't have {who} in your contacts."
    with pytest.raises(ValueError, match="unknown_contact"):
        Confirm.from_yaml(_write(tmp_path, bad))


def test_who_to_call_turns_my_into_your(confirm):
    # Review: "my friend" was repeated back as "I don't have my friend in your contacts."
    assert confirm.who_to_call("my friend").startswith("I don't have your friend in your contacts.")
    assert confirm.who_to_call("My wife").startswith("I don't have your wife in your contacts.")


@pytest.mark.parametrize(("name", "said"), [("Marco.", "Marco"), ("'Marco'", "Marco"), ("Marco!", "Marco")])
def test_who_to_call_drops_punctuation_at_the_ends(confirm, name, said):
    assert confirm.who_to_call(name).startswith(f"I don't have {said} in your contacts.")


def test_who_to_call_vague_word_with_punctuation_gets_the_list_only(confirm):
    assert confirm.who_to_call("Him.") == f"Who should I call? I can call {LIST}."
