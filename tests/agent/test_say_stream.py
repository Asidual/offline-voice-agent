from ova.agent.grammar import parse_output
from ova.agent.say_stream import SayStreamParser

OUT = (
    '{"in_scope":true,"call":{"name":"set_temperature","arguments":{"celsius":22}},'
    '"say":"Raising it to 22 \\"cozy\\" degrees.\\nDone.","remember":"Likes 22 degrees"}'
)


def _stream(text: str, size: int = 1) -> str:
    p = SayStreamParser()
    return "".join(p.feed(text[i : i + size]) for i in range(0, len(text), size))


def test_say_stream_char_by_char_equals_parsed_say():
    p = SayStreamParser()
    got = "".join(p.feed(c) for c in OUT)
    assert got == parse_output(OUT).say and p.done


def test_say_stream_any_chunk_size_equals_parsed_say():
    for size in (1, 2, 3, 5, 7, 11, len(OUT)):
        assert _stream(OUT, size) == parse_output(OUT).say


def test_say_stream_split_unicode_escape():
    p = SayStreamParser()
    s = p.feed('{"in_scope":true,"call":null,"say":"caf\\u00') + p.feed(
        'e9 ok","remember":null}'
    )
    assert s == "café ok"


def test_say_stream_surrogate_pair_split_across_chunks():
    text = '{"in_scope":true,"call":null,"say":"go \\ud83d\\ude00 now","remember":null}'
    assert _stream(text, 1) == "go \U0001f600 now" == parse_output(text).say


def test_say_stream_all_simple_escapes():
    text = '{"in_scope":true,"call":null,"say":"\\"\\\\\\/\\b\\f\\n\\r\\t","remember":null}'
    assert _stream(text, 1) == '"\\/\b\f\n\r\t' == parse_output(text).say


def test_argument_containing_say_key_does_not_confuse_parser():
    o = (
        '{"in_scope":true,"call":{"name":"play_media","arguments":'
        '{"query":"\\",\\"say\\":\\"x"}},"say":"Playing.","remember":null}'
    )
    p = SayStreamParser()
    assert "".join(p.feed(c) for c in o) == "Playing."


def test_nothing_emitted_before_say_starts_and_after_it_ends():
    p = SayStreamParser()
    assert p.feed('{"in_scope":true,"call":null,') == ""
    assert p.feed('"say":"Hel') == "Hel"
    assert not p.done
    assert p.feed('lo."') == "lo."
    assert p.done
    assert p.feed(',"remember":"x"}') == ""
    assert p.done


def test_closing_quote_and_trailing_text_in_same_chunk():
    p = SayStreamParser()
    assert p.feed('{"in_scope":false,"call":null,"say":"No.","remember":null}') == "No."
    assert p.done


def test_marker_split_across_chunks():
    p = SayStreamParser()
    assert p.feed('{"in_scope":true,"call":null,"sa') == ""
    assert p.feed('y":"') == ""
    assert p.feed("Hi") == "Hi"


def test_empty_say():
    p = SayStreamParser()
    assert p.feed('{"in_scope":true,"call":null,"say":"","remember":null}') == ""
    assert p.done
