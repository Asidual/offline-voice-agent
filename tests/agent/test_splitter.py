import pytest

from ova.agent.splitter import SentenceSplitter


def feed_all(s, text):
    out = []
    for c in text:
        out += s.feed(c)
    return out + s.flush()


def test_basic_sentences_and_abbreviations():
    s = SentenceSplitter(first_min_chars=1000)
    assert feed_all(s, "Head to 12 Baker St. now. It is 5.5 km away! Ready?") == [
        "Head to 12 Baker St. now.",
        "It is 5.5 km away!",
        "Ready?",
    ]


def test_first_chunk_early_flush_at_clause_only_once():
    s = SentenceSplitter(first_min_chars=25)
    assert feed_all(s, "Sure, setting the cabin to 22 degrees, and the fan to 3, right away.") == [
        "Sure, setting the cabin to 22 degrees,",
        "and the fan to 3, right away.",
    ]


def test_no_terminator_flushes_at_end():
    assert feed_all(SentenceSplitter(), "Okay") == ["Okay"]


def test_max_chars_hard_split():
    out = feed_all(SentenceSplitter(first_min_chars=1000, max_chars=20), "aaaa bbbb cccc dddd eeee ffff")
    assert all(len(c) <= 20 for c in out) and " ".join(out) == "aaaa bbbb cccc dddd eeee ffff"


def test_sentence_end_waits_for_following_whitespace():
    s = SentenceSplitter(first_min_chars=1000)
    assert s.feed("Hello.") == []
    assert s.feed(" ") == ["Hello."]
    assert s.feed("World") == []
    assert s.flush() == ["World"]


def test_number_is_not_split_but_sentence_ending_in_number_is():
    s = SentenceSplitter(first_min_chars=1000)
    assert feed_all(s, "Set it to 5.5 now. Then 3. Done") == ["Set it to 5.5 now.", "Then 3.", "Done"]


@pytest.mark.parametrize(
    "text",
    [
        "Ask Mr. Smith now.",
        "Ask Mrs. Smith now.",
        "Ask Ms. Smith now.",
        "Ask Dr. Smith now.",
        "Meet me on Main Ave. today.",
        "Meet me on Elm Rd. today.",
        "Take it approx. ten minutes.",
        "Walk vs. drive is a toss-up.",
        "Use a name, e.g. Anna, please.",
        "That is, i.e. the left one, fine.",
    ],
)
def test_abbreviations_do_not_split(text):
    assert feed_all(SentenceSplitter(first_min_chars=1000), text) == [text]


def test_abbreviation_match_is_case_insensitive_and_whole_word():
    s = SentenceSplitter(first_min_chars=1000)
    assert feed_all(s, "Ask DR. Smith. Be Fast. Go now.") == ["Ask DR. Smith.", "Be Fast.", "Go now."]


def test_closing_quote_after_terminator_still_splits():
    s = SentenceSplitter(first_min_chars=1000)
    assert feed_all(s, 'She said "go now." Then left.') == ['She said "go now."', "Then left."]


def test_clause_shorter_than_minimum_does_not_flush():
    s = SentenceSplitter(first_min_chars=25)
    assert feed_all(s, "Sure, doing it now. Done") == ["Sure, doing it now.", "Done"]


@pytest.mark.parametrize("boundary", [",", ";", ":", " —"])
def test_all_clause_boundaries_flush_first_chunk(boundary):
    s = SentenceSplitter(first_min_chars=10)
    out = feed_all(s, f"Setting the cabin now{boundary} then the fan")
    assert out == [f"Setting the cabin now{boundary}".strip(), "then the fan"]


def test_no_early_flush_after_a_sentence_chunk():
    # The first chunk is a sentence; later long clauses must not split.
    s = SentenceSplitter(first_min_chars=5)
    out = feed_all(s, "Okay. Setting the cabin to 22 degrees, and the fan to 3, right away.")
    assert out == ["Okay.", "Setting the cabin to 22 degrees, and the fan to 3, right away."]


def test_multi_char_feed_matches_char_by_char():
    text = "Sure, setting the cabin to 22 degrees, and Dr. Who is 5.5 km away! Ready? " + "x " * 120
    expected = feed_all(SentenceSplitter(first_min_chars=25, max_chars=60), text)
    for size in (2, 3, 7, 50, len(text)):
        s = SentenceSplitter(first_min_chars=25, max_chars=60)
        out = []
        for i in range(0, len(text), size):
            out += s.feed(text[i : i + size])
        assert out + s.flush() == expected


def test_chunks_are_stripped_and_non_empty():
    out = feed_all(SentenceSplitter(first_min_chars=1000), "  Hello.   \n\n  World!  ")
    assert out == ["Hello.", "World!"]
    assert SentenceSplitter().flush() == []
    assert feed_all(SentenceSplitter(), "   ") == []


def test_flush_resets_for_next_utterance():
    s = SentenceSplitter(first_min_chars=10)
    assert feed_all(s, "Setting the cabin now, then the fan") == ["Setting the cabin now,", "then the fan"]
    assert feed_all(s, "Setting the cabin now, then the fan") == ["Setting the cabin now,", "then the fan"]


def test_max_chars_applies_after_first_chunk_and_without_spaces():
    s = SentenceSplitter(first_min_chars=1, max_chars=10)
    out = feed_all(s, "Hi. " + "z" * 25)
    assert out[0] == "Hi."
    assert all(len(c) <= 10 for c in out) and "".join(out[1:]) == "z" * 25
