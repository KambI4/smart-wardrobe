import pytest
from ml.search import InvalidRefinement, refinement_terms


@pytest.mark.parametrize(("text", "terms"), [
    ("такое же, но бордовое", ["burgundy"]),
    ("белое и без рукавов", ["white", "sleeveless"]),
    ("с длинным рукавом", ["long sleeves"]),
])
def test_photo_refinement(text, terms):
    assert refinement_terms(text) == terms


@pytest.mark.parametrize("text", ["не красное", "красное или синее", "подешевле", "без рукавов и с длинным рукавом"])
def test_unsupported_photo_refinement(text):
    with pytest.raises(InvalidRefinement):
        refinement_terms(text)
