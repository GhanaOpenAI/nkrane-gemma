import re

import pytest

from inference.marker_bracketing import MarkerBracketingMixin


class Harness(MarkerBracketingMixin):
    def __init__(self):
        self._nlp = None
        self._protect = None
        self._marker = None
        self.use_protect_list = False


@pytest.fixture(scope="module")
def harness():
    return Harness()


# ---------- repair_tags ----------

def test_repair_tags_fixes_model_typo():
    raw = "Ns\u025bm b\u025bn na <John Mahamra> kae?"
    out = MarkerBracketingMixin.repair_tags(raw, ["John Mahama"])
    assert "<John Mahama>" in out


def test_repair_tags_keeps_exact_phrase():
    raw = "meb\u025btumi anya <Kumasi>?"
    out = MarkerBracketingMixin.repair_tags(raw, ["Kumasi"])
    assert "<Kumasi>" in out


def test_repair_tags_no_phrases_returns_raw():
    raw = "S\u025b <foo> bar"
    assert MarkerBracketingMixin.repair_tags(raw, []) == raw


def test_repair_tags_keeps_brackets_for_glossary():
    raw = "<New credit facilitu> no y\u025b pa."
    out = MarkerBracketingMixin.repair_tags(raw, ["new credit facility"])
    assert "<new credit facility>" in out


# ---------- named-entity bracketing ----------

def test_person_name_is_bracketed(harness):
    text = "What statements did John Mahama make during his last interview?"
    out, phrases = harness._bracket_named_entities(text, [])
    assert "<John Mahama>" in out
    assert "John Mahama" in phrases


def test_existing_brackets_are_not_nested(harness):
    text = "He met <John Mahama> yesterday."
    out, _ = harness._bracket_named_entities(text, ["John Mahama"])
    assert out == text


def test_sentence_initial_single_word_not_bracketed(harness):
    text = "Where can I find affordable hotels in Kumasi?"
    out, _ = harness._bracket_named_entities(text, [])
    assert not out.startswith("<Where")
    assert "<Kumasi>" in out


def test_multiword_capitalized_run_is_bracketed(harness):
    text = "the Bank of Ghana building"
    out, phrases = harness._bracket_named_entities(text, [])
    assert re.search(r"<(the )?Bank of Ghana>", out)
    assert any("Bank of Ghana" in p for p in phrases)
