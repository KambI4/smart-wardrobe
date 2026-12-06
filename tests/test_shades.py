from PIL import Image, ImageDraw
from ml.attributes import attributes
from ml.shades import SHADES, fabric_scores, requested_shade


def test_foreground_shade_outweighs_edges():
    for shade, colour in (("navy", "#1b2847"), ("burgundy", "#772338"), ("olive", "#626c36")):
        image = Image.new("RGB", (100, 150), "#eeeeee")
        draw = ImageDraw.Draw(image)
        draw.rectangle((24, 22, 76, 125), fill=colour)
        draw.rectangle((70, 26, 79, 80), fill="#ba875f")
        scores = fabric_scores(image)
        assert SHADES[scores.index(max(scores))] == shade


def test_single_colour_intent():
    assert attributes("dark blue dress") == ("dresses", ("navy",))
    assert requested_shade("olive green sleeveless dress") == "olive"
    assert requested_shade("navy and white striped shirt") is None
    assert requested_shade("not burgundy") is None
    assert requested_shade(None) is None

def test_gray_jacket_panels_outweigh_the_underlayer():
    from ml.shades import gray_outerwear_score
    from PIL import Image, ImageDraw

    def layered(shell, shirt):
        photo = Image.new("RGB", (64, 80), "white")
        draw = ImageDraw.Draw(photo)
        draw.rectangle((8, 10, 55, 70), fill=shell)
        draw.rectangle((25, 12, 38, 68), fill=shirt)
        return photo

    assert gray_outerwear_score(layered("gray", "steelblue")) > gray_outerwear_score(layered("steelblue", "gray"))
