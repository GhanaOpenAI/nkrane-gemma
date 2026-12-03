from inference.np_marker import NounPhraseMarker


def test_snap_subword_span_to_full_word():
    text = "Beekeeping and bee colonies are important."
    assert NounPhraseMarker._snap_to_words(text, [(0, 3)]) == [(0, 10)]


def test_snap_keeps_whole_word_spans():
    text = "The bee colonies are important."
    assert NounPhraseMarker._snap_to_words(text, [(4, 7)]) == [(4, 7)]


def test_snap_joins_hyphenated_words():
    text = "The co-founder met us."
    assert NounPhraseMarker._snap_to_words(text, [(4, 6)]) == [(4, 14)]
