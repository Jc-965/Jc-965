"""The stack section: each language and tool as a small drawing of its own logo."""

import functools

import numpy as np
from PIL import Image

import content
from ascii_art import DATA, LOOP, cells, label, shade
from lettering import title

COLUMNS, ROWS = 20, 11
WIDTH, HEIGHT = 2.4, 4.4
TOP = 133

# These logo files show the logo on a colored tile. The others are black on white.
TILED = ("java", "aws")
# These logos are solid squares with the letters cut out. Draw the letters.
CUT_OUT = ("typescript", "javascript")


def logo(name):
    """Return how much of each cell a logo covers, from 0 to 1, centered in the grid."""
    pixels = np.asarray(Image.open(DATA / "logos" / f"{name}.png").convert("RGB"), float)
    border = 14
    if name in TILED:
        ink = np.clip(np.abs(pixels - pixels[200, 14]).sum(axis=2) / 150, 0, 1)
        border = 30
    else:
        ink = 1 - pixels.mean(axis=2) / 255
    if name in CUT_OUT:
        ink = 1 - ink
    if name in TILED + CUT_OUT:
        inner = np.zeros_like(ink)
        inside = slice(border, -border)
        inner[inside, inside] = ink[inside, inside]
        ink = inner

    # Crop to the logo, then fit it to the grid without changing its proportions.
    rows, columns = np.nonzero(ink > 0.3)
    ink = ink[rows.min() : rows.max() + 1, columns.min() : columns.max() + 1]
    height, width = ink.shape
    scale = min(COLUMNS * WIDTH / width, ROWS * HEIGHT / height)
    size = max(1, round(width * scale / WIDTH)), max(1, round(height * scale / HEIGHT))
    image = Image.fromarray((ink * 255).astype("uint8")).resize(size, Image.BOX)
    coverage = np.asarray(image, float) / 255

    # Strengthen thin logos so they are as visible as solid ones.
    coverage = np.clip(coverage / np.percentile(coverage[coverage > 0.12], 80), 0, 1) ** 0.8
    grid = np.zeros((ROWS, COLUMNS))
    y, x = (ROWS - size[1]) // 2, (COLUMNS - size[0]) // 2
    grid[y : y + size[1], x : x + size[0]] = coverage
    return grid


@functools.cache
def icons():
    """Return the coverage, characters, position, and label of every icon."""
    result = []
    for group, (_, items) in enumerate(content.STACK):
        for index, (name, text) in enumerate(items):
            coverage = logo(name)
            characters = shade(0.12 + coverage * 0.72, coverage > 0.22)
            x, y = 38 + group * 261 + index % 4 * 62, TOP + index // 4 * 84
            result.append((coverage, characters, x, y, text))
    return result


def still():
    """Return the parts that do not move: icons, labels, and category names."""
    placement = {"width": WIDTH, "height": HEIGHT, "group": "logo"}
    drawings, labels = [], []
    for coverage, characters, x, y, text in icons():
        drawings.append(cells(characters, np.where(coverage > 0.5, 1, 2), x, y, **placement))
        labels.append(label(x + COLUMNS * WIDTH / 2, y + 64, text, 9.4, anchor="middle"))
    for group, (name, _) in enumerate(content.STACK):
        labels.append(label(38 + group * 261, TOP - 16, name, 12.5, "muted"))
    return f'<g class="art">{"".join(drawings)}</g>' + "".join(labels)


def highlight(frame):
    """Redraw the cells under a band of light that crosses the section once per loop."""
    drawings = [title("STACK", frame, y=39)]
    column, row = np.arange(COLUMNS)[None] * WIDTH, np.arange(ROWS)[:, None] * HEIGHT
    for _, characters, x, y, _ in icons():
        distance = x + column + (row + y - TOP) * 0.7 - (frame / LOOP * 1250 - 200)
        lit = np.where(np.abs(distance) < 24, characters, " ")
        if (lit != " ").any():
            flare = np.full(lit.shape, 4)
            drawings.append(cells(lit, flare, x, y, WIDTH, HEIGHT, group="logo"))
    return "".join(drawings)
