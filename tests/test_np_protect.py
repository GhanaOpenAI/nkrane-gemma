import spacy
import pytest

from inference.np_protect import ProtectListMarker


TERMS = [
    "new credit facility",
    "credit facility",
    "overdraft",
    "beekeeping",
    "bee colonies",
    "co-founder",
    "north",
    "research and development",
]


@pytest.fixture(scope="module")
def nlp():
    return spacy.load("en_core_web_sm", disable=["ner", "lemmatizer"])


@pytest.fixture(scope="module")
def marker(tmp_path_factory):
    path = tmp_path_factory.mktemp("vocab") / "protect.tsv"
    path.write_text("".join(f"{t}\t1\n" for t in TERMS), encoding="utf-8")
    return ProtectListMarker(str(path))


def test_coordination_is_split(marker, nlp):
    text = "The new credit facility and credit facility were approved."
    out, applied = marker.mark(text, nlp(text))
    assert out == "The <new credit facility> and <credit facility> were approved."
    assert "new credit facility and credit facility" not in applied


def test_comma_coordination_is_split(marker, nlp):
    text = "The new credit facility, credit facility, and overdraft were approved."
    out, _ = marker.mark(text, nlp(text))
    assert out == (
        "The <new credit facility>, <credit facility>, and <overdraft> were approved."
    )


def test_hyphen_text_is_preserved(marker, nlp):
    text = "The co-founder met the co-founder."
    out, applied = marker.mark(text, nlp(text))
    assert out == "The <co-founder> met the <co-founder>."
    assert "co - founder" not in applied


def test_existing_brackets_are_skipped(marker, nlp):
    text = "The <new credit facility> is ready."
    out, applied = marker.mark(text, nlp(text))
    assert out == text
    assert applied == []


def test_and_inside_a_term_is_kept(marker, nlp):
    text = "We need research and development and a credit facility."
    out, _ = marker.mark(text, nlp(text))
    assert "<research and development>" in out
    assert "<credit facility>" in out


def test_gerund_verb_is_not_bracketed(marker, nlp):
    text = "They are beekeeping in the north."
    _, applied = marker.mark(text, nlp(text))
    assert "beekeeping" not in [a.lower() for a in applied]


def test_gerund_noun_is_bracketed(marker, nlp):
    text = "Beekeeping is common in the north."
    _, applied = marker.mark(text, nlp(text))
    assert "beekeeping" in [a.lower() for a in applied]


def test_attributive_gerund_is_bracketed_without_swallowing_and(marker, nlp):
    text = "Beekeeping and bee colonies are important."
    out, applied = marker.mark(text, nlp(text))
    assert out == "<Beekeeping> and <bee colonies> are important."
    assert "Beekeeping and bee colonies" not in applied


def test_bracket_blanked_parse_recovers_gerund_subject(marker, nlp):
    text = "Beekeeping and <bee colonies> are important."
    parse_text = text.replace("<", " ").replace(">", " ")
    out, applied = marker.mark(text, nlp(parse_text))
    assert out == "<Beekeeping> and <bee colonies> are important."
    assert [a.lower() for a in applied] == ["beekeeping"]
