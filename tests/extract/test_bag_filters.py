import pytest
import spacy

from textacy.extract import to_bag_of_terms


def test_ngram_filters_apply_before_counting_terms():
    doc = spacy.blank("en")("the red fox")
    assert to_bag_of_terms(doc, ngs=2, by="lower_", filter_stops=False) == {
        "the red": 1, "red fox": 1
    }
    assert to_bag_of_terms(doc, ngs=2, by="lower_") == {"red fox": 1}
    with pytest.raises(ValueError, match="n-gram sizes"):
        to_bag_of_terms(doc, ents=True, filter_stops=False)
