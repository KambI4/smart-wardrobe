from ml.attributes import attributes


def test_translated_query_preserves_garment_and_requested_attributes():
    assert attributes("Olive dress without sleeves") == ("dresses", ("olive", "sleeveless"))
    assert attributes("olive green sleeveless dress") == ("dresses", ("olive", "sleeveless"))
    assert attributes("white cropped trousers") == ("pants", ("white", "cropped"))
    assert attributes("a dress or a skirt") == (None, ())
