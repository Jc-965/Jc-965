"""Section titles and project names drawn as pixel lettering."""

import numpy as np

from ascii_art import LOOP, cells

# Rows of each letter, top to bottom.
TITLE_FONT = {
    "A": "01110 10001 10001 11111 10001 10001 10001",
    "C": "01111 10000 10000 10000 10000 10000 01111",
    "D": "11110 10001 10001 10001 10001 10001 11110",
    "E": "11111 10000 10000 11110 10000 10000 11111",
    "J": "00111 00001 00001 00001 00001 10001 01110",
    "K": "10001 10010 10100 11000 10100 10010 10001",
    "L": "10000 10000 10000 10000 10000 10000 11111",
    "N": "10001 11001 10101 10011 10001 10001 10001",
    "O": "01110 10001 10001 10001 10001 10001 01110",
    "P": "11110 10001 10001 11110 10000 10000 10000",
    "R": "11110 10001 10001 11110 10100 10010 10001",
    "S": "01111 10000 10000 01110 00001 00001 11110",
    "T": "11111 00100 00100 00100 00100 00100 00100",
    "W": "10001 10001 10001 10101 10101 11011 10001",
    "Y": "10001 10001 01010 00100 00100 00100 00100",
}
NAME_FONT = {
    "A": "0110 1001 1111 1001 1001",
    "B": "1110 1001 1110 1001 1110",
    "C": "0111 1000 1000 1000 0111",
    "D": "1110 1001 1001 1001 1110",
    "E": "1111 1000 1110 1000 1111",
    "F": "1111 1000 1110 1000 1000",
    "I": "111 010 010 010 111",
    "K": "1001 1010 1100 1010 1001",
    "L": "1000 1000 1000 1000 1111",
    "M": "10001 11011 10101 10001 10001",
    "N": "1001 1101 1011 1001 1001",
    "O": "0110 1001 1001 1001 0110",
    "P": "1110 1001 1110 1000 1000",
    "R": "1110 1001 1110 1010 1001",
    "S": "0111 1000 0110 0001 1110",
    "T": "11111 00100 00100 00100 00100",
    "U": "1001 1001 1001 1001 0110",
    "W": "10001 10001 10101 11011 10001",
    "[": "11 10 10 10 11",
    "]": "11 01 01 01 11",
    "↗": "01111 00011 00101 01001 10000",
}


# Sizes of the three kinds of lettering: font, character width, row height, and the group
# that sets the font size. A pixel is two characters wide, which makes it about square.
TITLE = TITLE_FONT, 3.36, 6.1, "fine"
PROJECT = NAME_FONT, 2.7, 4.9, "name"
BUTTON = NAME_FONT, 2.2, 4.0, "button"


def compose(text, font, gaps=None):
    """Return the pixels of a word, two characters wide each, and the letter of each column.

    Letters are one pixel apart. ``gaps`` sets the space, in pixels, after given letters.
    """
    glyphs, owners = [], []
    for letter in text:
        if letter == " ":
            glyph = np.zeros((len(glyphs[0]), 2), bool)
        else:
            rows = font[letter].split()
            glyph = np.array([[pixel == "1" for pixel in row] for row in rows])
        glyph = np.pad(glyph, ((0, 0), (0, (gaps or {}).get(letter, 1))))
        glyphs.append(np.repeat(glyph, 2, axis=1))
        owners += [letter] * glyphs[-1].shape[1]
    return np.hstack(glyphs), np.array(owners)


def lettering(pixels, phase, shadow, **placement):
    """Draw a bitmap with a highlight that crosses it once as ``phase`` goes from 0 to 1."""
    rows, columns = pixels.shape
    position = np.arange(columns)[None] + np.arange(rows)[:, None] * 1.2
    light = np.exp(-(((position - (phase * (columns + 70) - 35)) / 5) ** 2))
    below = np.zeros_like(pixels)
    if shadow:
        below[1:, 1:] = pixels[:-1, :-1]
    letters = np.where(light > 0.4, "@", np.where(light > 0.12, "%", "#"))
    characters = np.where(pixels, letters, np.where(below, ":", " "))
    classes = np.where(pixels, np.where(light > 0.4, 4, 0), 3)
    return cells(characters, classes, **placement)


def title(text, frame, y, x=38):
    font, width, height, group = TITLE
    pixels, _ = compose(text, font)
    placement = {"x": x, "y": y, "width": width, "height": height, "group": group}
    return lettering(pixels, frame / LOOP, shadow=True, **placement)


def project_name(text, phase, x, y):
    font, width, height, group = PROJECT
    pixels, _ = compose(text.upper(), font)
    placement = {"x": x, "y": y, "width": width, "height": height, "group": group}
    return lettering(pixels, phase % 1, shadow=False, **placement)


def button_pixels(text):
    """Return the pixels of a bracketed link label with an arrow, and which are accents."""
    font = BUTTON[0]
    word, _ = compose(text.upper(), font)
    start, _ = compose("[", font, {"[": 2})
    end, _ = compose("↗]", font, {"↗": 2, "]": 0})
    space = np.zeros((len(word), 2), bool)
    pixels = np.hstack([start, word, space, end])
    accent = np.ones(pixels.shape[1], bool)
    accent[start.shape[1] : start.shape[1] + word.shape[1]] = False
    return pixels, accent


def button_width(text):
    return button_pixels(text)[0].shape[1] * BUTTON[1]


def button(text, frame, phase, x, y):
    """Draw a link label. The brackets and arrow use the accent color and stay still."""
    _, width, height, group = BUTTON
    pixels, accent = button_pixels(text)
    placement = {"x": x, "y": y, "width": width, "height": height, "group": group}
    word = lettering(pixels & ~accent, (frame / LOOP + phase) % 1, shadow=False, **placement)
    marks = np.where(pixels & accent, "#", " ")
    return word + cells(marks, np.ones(marks.shape, int), **placement)
