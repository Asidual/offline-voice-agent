import re

import pytest

from ova.agent.grammar import AgentOutput, ToolCall, build_gbnf, parse_output
from ova.agent.vehicle import FUNCTIONS, FunctionSpec, Param

OUT = (
    '{"in_scope":true,"call":{"name":"set_temperature","arguments":{"celsius":22}},'
    '"say":"Raising it to 22 \\"cozy\\" degrees.\\nDone.","remember":"Likes 22 degrees"}'
)


def test_parse_output():
    o = parse_output(OUT)
    assert o.call == ToolCall("set_temperature", {"celsius": 22})
    assert o.say == 'Raising it to 22 "cozy" degrees.\nDone.' and o.remember == "Likes 22 degrees"
    assert o.in_scope is True


def test_parse_output_null_call_and_remember():
    o = parse_output('{"in_scope":false,"call":null,"say":"Sorry.","remember":null}')
    assert o == AgentOutput(in_scope=False, call=None, say="Sorry.", remember=None)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "not json",
        '{"in_scope":true,"call":null,"say":"cut off',
        "[]",
        '{"call":null,"say":"x","remember":null}',  # missing in_scope
        '{"in_scope":true,"call":null,"remember":null}',  # missing say
        '{"in_scope":true,"call":null,"say":"x"}',  # missing remember
        '{"in_scope":true,"say":"x","remember":null}',  # missing call
        '{"in_scope":"yes","call":null,"say":"x","remember":null}',
        '{"in_scope":true,"call":null,"say":3,"remember":null}',
        '{"in_scope":true,"call":null,"say":"x","remember":3}',
        '{"in_scope":true,"call":"set_fan","say":"x","remember":null}',
        '{"in_scope":true,"call":{"arguments":{}},"say":"x","remember":null}',
        '{"in_scope":true,"call":{"name":"set_fan"},"say":"x","remember":null}',
        '{"in_scope":true,"call":{"name":"set_fan","arguments":[]},"say":"x","remember":null}',
        '{"in_scope":true,"call":{"name":3,"arguments":{}},"say":"x","remember":null}',
    ],
)
def test_parse_output_rejects_malformed(text):
    with pytest.raises(ValueError):
        parse_output(text)


def _rules(g: str) -> dict[str, str]:
    rules = {}
    for line in g.splitlines():
        if line.strip():
            name, _, body = line.partition(" ::= ")
            assert body, f"not a rule line: {line!r}"
            assert name not in rules, f"duplicate rule {name}"
            rules[name] = body
    return rules


def _strip_literals_and_classes(body: str) -> str:
    body = re.sub(r'"(?:[^"\\]|\\.)*"', " ", body)  # string literals
    return re.sub(r"\[(?:[^\]\\]|\\.)*\]", " ", body)  # character classes


def test_grammar_shape():
    g = build_gbnf(FUNCTIONS)
    for f in FUNCTIONS:
        assert f'\\"{f.name}\\"' in g
    assert "ws ::=" not in g and g.index("in_scope") < g.index("say") < g.index("remember")


def test_root_rule_comes_first():
    assert build_gbnf(FUNCTIONS).startswith("root ::= ")


def test_grammar_is_well_formed_gbnf():
    rules = _rules(build_gbnf(FUNCTIONS))
    for name in rules:
        assert re.fullmatch(r"[a-z0-9-]+", name), name
    referenced = set()
    for body in rules.values():
        referenced |= set(re.findall(r"[a-z][a-z0-9-]*", _strip_literals_and_classes(body)))
    assert referenced <= set(rules), referenced - set(rules)
    assert set(rules) - referenced == {"root"}, "unused rules"


def test_grammar_fixed_pieces():
    g = build_gbnf(FUNCTIONS)
    assert 'integer ::= "-"? ("0" | [1-9] [0-9]{0,2})\n' in g
    assert r'\"in_scope\":' in g and r'\"call\":' in g and r'\"say\":' in g
    assert r'\"remember\":' in g
    assert "\n " not in g and "ws" not in g.replace("arguments", "")


def test_grammar_function_with_params_in_declared_order():
    f = FunctionSpec(
        "two_args",
        "d",
        [Param("b_second", "string"), Param("a_first", "integer", minimum=0, maximum=5)],
    )
    g = build_gbnf([f])
    assert g.index("b_second") < g.index("a_first")
    assert r'\"name\":\"two_args\"' in g


def test_grammar_enum_literals():
    g = build_gbnf(FUNCTIONS)
    for value in ("pause", "resume", "next", "previous", "stop", "fuel_percent", "range_km"):
        assert f'\\"{value}\\"' in g


def test_grammar_zero_param_function_has_empty_arguments():
    g = build_gbnf([FunctionSpec("ping", "d", [])])
    assert r'\"arguments\":{}' in g


def test_grammar_string_rule_forbids_raw_control_chars_and_allows_escapes():
    rules = _rules(build_gbnf(FUNCTIONS))
    assert r"\x00-\x1F" in rules["char"]
    assert r'["\\/bfnrt]' in rules["char"] and '"u" [0-9a-fA-F]{4}' in rules["char"]


def test_integer_rule_disallows_leading_zeros():
    """`007` must not be derivable: a digit sequence either is "0" or starts with 1-9."""
    body = _rules(build_gbnf(FUNCTIONS))["integer"]
    assert body == '"-"? ("0" | [1-9] [0-9]{0,2})'
    assert "[0-9]{1,3}" not in body
