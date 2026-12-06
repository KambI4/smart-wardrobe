from ml.attributes import attributes


def test_translated_query_preserves_garment_and_requested_attributes():
    assert attributes("Olive dress without sleeves") == ("dresses", ("olive", "sleeveless"))
    assert attributes("olive green sleeveless dress") == ("dresses", ("olive", "sleeveless"))
    assert attributes("white cropped trousers") == ("pants", ("white", "cropped"))
    assert attributes("a dress or a skirt") == (None, ())

def test_catalogue_translation_keeps_attributes_and_defers_unknown_phrases():
    from ml.attributes import catalogue_english
    assert attributes(catalogue_english("Чёрная юбка в полоску")) == ("skirts", ("black", "striped"))
    assert attributes(catalogue_english("серая юбка в клетку")) == ("skirts", ("gray", "plaid"))
    assert catalogue_english("платье без рисунка") is None
    assert catalogue_english("платье не красное") is None


def test_refined_shortlist_prefers_requested_cut_and_keeps_target_colour(tmp_path):
    import sqlite3
    from ml.attributes import matching_demo_rows

    path = tmp_path / "manifest.db"
    with sqlite3.connect(path) as db:
        db.execute("CREATE TABLE records (id, product_id, category1, category2, category3, text, split)")
        db.executemany("INSERT INTO records VALUES (?, ?, 'skirts', ?, ?, ?, 'train')", [
            (1, "a", "mini skirts", "blue mini skirt", "blue skirt"),
            (2, "b", "knee length skirts", "blue pencil skirt", "blue skirt"),
            (3, "c", "knee length skirts", "red pencil skirt", "red skirt"),
        ])
    assert matching_demo_rows(path, 0, "skirts", ("blue",)) == [1, 2]
    assert matching_demo_rows(path, 0, "skirts", ("blue",), "knee length skirts", ("pencil",)) == [2, 1]
