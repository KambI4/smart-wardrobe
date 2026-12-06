from ml.visual_checks import weak_features


def test_title_can_resolve_only_a_close_visual_comparison():
    margins = {"gray": [-.009], "denim": [-.02], "cropped": [-.008]}
    item = {"category3": "grey jacket", "category2": "denim jackets"}
    assert weak_features(margins, 0, item) == ["denim", "cropped"]
