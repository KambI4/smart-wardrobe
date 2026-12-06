"""Soft colour evidence from a central fabric region on single-garment photos."""
import re
import numpy as np
from PIL import Image

from ml.attributes import ATTRIBUTES, matches

# HSV centres (hue in degrees), followed by tolerances for hue, saturation, value.
# Two olive centres cover muted yellow-green cloth under different illumination.
PALETTE = {
    "olive": [(62, .46, .40, 18, .25, .24), (74, .26, .46, 17, .18, .24)],
    "burgundy": [(346, .66, .40, 17, .30, .22), (359, .70, .36, 13, .28, .20)],
    "navy": [(225, .51, .25, 22, .28, .18), (217, .64, .33, 16, .25, .19)],
}
SHADES = tuple(PALETTE)


def requested_shade(query):
    if not query or re.search(r"\b(not|except|or)\b", query, re.I):
        return None
    found = [shade for shade in SHADES if matches(ATTRIBUTES[shade], query)]
    if len(found) != 1:
        return None
    # Do not impose a dominant colour on e.g. "navy and white striped shirt".
    other_colours = set(("green", "blue", "red", "white", "black", "pink", "yellow",
                         "purple", "orange", "gray", "beige", "brown"))
    other_colours.discard({"olive":"green", "burgundy":"red", "navy":"blue"}[found[0]])
    return None if any(matches(ATTRIBUTES[c], query) for c in other_colours) else found[0]


def fabric_scores(image):
    thumbnail = image.convert("RGB").resize((48, 64), Image.Resampling.BILINEAR)
    rgb = np.asarray(thumbnail, dtype=np.float32) / 255
    hsv = np.asarray(thumbnail.convert("HSV"), dtype=np.float32) / 255
    h, s, v = hsv.transpose(2, 0, 1)
    h = h * 360
    y, x = np.mgrid[0:64, 0:48]
    weight = np.exp(-.5 * (((x - 23.5) / 9)**2 + ((y - 31) / 14)**2))
    # Suppress pixels matching the backdrop at the corners. De-emphasise warm
    # skin-like tones rather than removing them: brown/red cloth can overlap.
    corners = rgb[[0, 0, -1, -1], [0, -1, 0, -1]]
    background = np.median(corners, axis=0)
    if np.median(np.linalg.norm(corners - background, axis=1)) < .10:
        weight *= np.clip(np.linalg.norm(rgb - background, axis=2) / .18, .08, 1)
    skin_like = (h > 7) & (h < 43) & (s > .13) & (s < .68) & (v > .43)
    weight *= np.where(skin_like, .25, 1.)
    result = []
    for centres in PALETTE.values():
        evidence = np.zeros_like(h)
        for hue, sat, value, dh, ds, dv in centres:
            dist = np.abs((h - hue + 180) % 360 - 180)
            similarity = np.exp(-.5 * ((dist/dh)**2 + ((s-sat)/ds)**2 + ((v-value)/dv)**2))
            evidence = np.maximum(evidence, similarity)
        result.append(np.average(evidence, weights=weight))
    return result


def gray_outerwear_score(image):
    """Estimate neutral midtones on the two outer panels of a jacket."""
    rgb = np.asarray(image.convert("RGB").resize((64, 80)), dtype=float) / 255
    background = np.median(rgb[[0, 0, -1, -1], [0, -1, 0, -1]], axis=0)
    values = []
    for row in rgb[16:49]:
        foreground = np.flatnonzero(np.linalg.norm(row - background, axis=1) > .18)
        if len(foreground) < 14:
            continue
        left, right = foreground[[0, -1]]
        width = right - left
        for start, end in ((.07, .32), (.68, .93)):
            panel = row[left + int(start*width):left + int(end*width)]
            light = panel.mean(axis=1)
            chroma = np.ptp(panel, axis=1)
            values.extend(np.exp(-.5*(chroma/.058)**2) *
                          np.clip((light-.09)/.15, 0, 1) * np.clip((.95-light)/.16, 0, 1))
    return float(np.mean(values)) if values else 0.
