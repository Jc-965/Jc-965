"""Turn grids of characters into animated SVG files.

A drawing is a pair of arrays: one character and one color class per cell. Animations
are lists of drawings that CSS shows one at a time, because GitHub strips scripts from
SVG images. The font is embedded so the columns line up on every machine.
"""

import base64
import functools
import io
from pathlib import Path

import numpy as np
from fontTools import subset
from fontTools.ttLib import TTFont
from fontTools.varLib.instancer import instantiateVariableFont

DATA = Path(__file__).parent / "data"
TAU = 2 * np.pi

# Characters from dark to bright. The first is the empty cell.
RAMP = np.array(list(" .·:-=+*#%@"))

# Cell size in pixels. A character is 0.6 em wide, so each width matches a font size.
CELL_W, CELL_H = 4.8, 9

# Both are powers of two, so every frame's start and end time is exact. A rounded time would
# leave two frames, or none, visible for a moment, and the image would flash.
FPS = 8
LOOP = 64

# Color classes: 0 ink, 1 amber, 2 brown, 3 dim, 4 flare. Classes 5 to 9 repeat them in
# quieter tones for scenery that has to stay behind the lettering.
# The images have no background of their own, so the page shows through. The colors are chosen
# for GitHub's default pages, #0d1117 in the dark theme and #ffffff in the light one.
SCENERY = 5
THEMES = {
    "dark": {
        "weight": 500,
        "ink": "#f9ecd5",
        "body": "#c3b399",
        "muted": "#a07a4c",
        "date": "#c3975e",
        "accent": "#f1bd6d",
        "classes": (
            *("#f9ecd5", "#f1bd6d", "#bb894d", "#725633", "#fff8dc"),
            *("#aa8c5d", "#8b6b40", "#684d2d", "#42321f", "#cd9f5b"),
        ),
    },
    "light": {
        "weight": 700,
        "ink": "#291c0e",
        "body": "#5f4a33",
        "muted": "#90631e",
        "date": "#7d5313",
        "accent": "#a75207",
        "classes": (
            *("#291c0e", "#af580b", "#c07d2e", "#dabe91", "#e1770e"),
            *("#c69c66", "#d2ae7c", "#e0c69f", "#efe1c7", "#da9f51"),
        ),
    },
}


@functools.cache
def font_bytes(weight, characters=None):
    """Return JetBrains Mono at one weight, as TTF, or as a WOFF2 subset if given characters."""
    font = TTFont(DATA / "jetbrains-mono.woff2")
    font.flavor = None
    instantiateVariableFont(font, {"wght": weight}, inplace=True)
    if characters:
        options = subset.Options()
        options.layout_features = []
        options.hinting = False
        subsetter = subset.Subsetter(options)
        subsetter.populate(text=characters)
        subsetter.subset(font)
        font.flavor = "woff2"
    buffer = io.BytesIO()
    font.save(buffer)
    return buffer.getvalue()


def noise(*coordinates):
    """Return a repeatable pseudo-random value in [0, 1) for each coordinate tuple."""
    weights = (12.9898, 78.233, 37.719)
    total = sum(np.asarray(c, float) * w for c, w in zip(coordinates, weights, strict=False))
    value = np.sin(total) * 43758.5453
    return value - np.floor(value)


def shade(brightness, visible):
    """Map brightness in [0, 1) to characters, leaving cells that are not visible empty."""
    level = 1 + np.clip((np.clip(brightness, 0, 0.99) * 10).astype(int), 0, 9)
    return RAMP[np.where(visible, level, 0)]


def escape(text):
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cells(characters, classes, x=0, y=0, width=CELL_W, height=CELL_H, group=None):
    """Return SVG text for a drawing whose top left corner is at (x, y).

    Each run of cells becomes one tspan. Gaps of up to eight cells are bridged with spaces,
    which takes fewer bytes than starting another tspan.
    """
    output = []
    for color in np.unique(classes):
        mask = (classes == color) & (characters != " ")
        spans = []
        for row in np.nonzero(mask.any(axis=1))[0]:
            columns = np.nonzero(mask[row])[0]
            for run in np.split(columns, np.nonzero(np.diff(columns) > 9)[0] + 1):
                first, last = run[0], run[-1] + 1
                text = "".join(np.where(mask[row, first:last], characters[row, first:last], " "))
                left, baseline = x + first * width, y + (row + 0.8) * height
                spans.append(f'<tspan x="{left:.1f}" y="{baseline:.1f}">{escape(text)}</tspan>')
        if spans:
            output.append(f'<text class="c{color}">{"".join(spans)}</text>')
    drawing = "".join(output)
    return f'<g class="{group}">{drawing}</g>' if group else drawing


def label(x, y, text, size=13, tone="body", anchor="start"):
    """Return one line of regular text. ``tone`` names a text color of the theme."""
    return (
        f'<text x="{x:g}" y="{y:g}" font-size="{size}" text-anchor="{anchor}" '
        f'class="{tone}">{escape(text)}</text>'
    )


def rule(path, opacity):
    return f'<path d="{path}" class="line" stroke-opacity="{opacity}"/>'


def arrow(x, y):
    return f'<path d="M{x:g} {y:g}l7-7m-5.25 0h5.25v5.25" class="line" stroke-width="1.2"/>'


# The GitHub logo from Simple Icons (CC0), on a 24 pixel grid.
GITHUB = (
    "M12 .297c-6.63 0-12 5.373-12 12 0 5.303 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 "
    "0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61C4.422 18.07 3.633 17.7 3.633 "
    "17.7c-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 "
    "1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 "
    "0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267"
    " 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24"
    " 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 "
    "1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 22.092 24 17.592 "
    "24 12.297c0-6.627-5.373-12-12-12"
)
# A briefcase on the same grid.
BRIEFCASE = "M2.5 7.5h19v13h-19zM8.5 7.5v-4h7v4M2.5 13h7.5m4 0h7.5M10 11.5h4v3h-4z"


def icon(name, x, y, size=13):
    """Return the ``github`` or ``portfolio`` icon with its top left corner at (x, y)."""
    if name == "github":
        shape = f'<path d="{GITHUB}" class="accent"/>'
    else:
        shape = f'<path d="{BRIEFCASE}" class="line" stroke-width="2"/>'
    return f'<g transform="translate({x:g} {y:g}) scale({size / 24:.4f})">{shape}</g>'


def style(theme):
    """Return the stylesheet for the fonts and colors of one image."""
    colors = THEMES[theme]
    printable = "".join(map(chr, range(32, 127))) + "·’–©"
    font = base64.b64encode(font_bytes(colors["weight"], printable)).decode()
    rules = [
        f"@font-face{{font-family:J;src:url(data:font/woff2;base64,{font})}}",
        'text{font-family:J,"JetBrains Mono",Menlo,monospace;white-space:pre}',
        # Font sizes for the cell sizes used by art, project names, titles, logos, and links.
        ".art text{font-size:8px}.art .name text{font-size:4.5px}",
        ".art .fine text{font-size:5.6px}.art .logo text{font-size:4px}",
        ".art .button text{font-size:3.667px}",
        ".line{fill:none;stroke:" + colors["accent"] + "}",
        "@keyframes blink{50%{opacity:0}}.cursor{animation:blink 1.1s step-end infinite}",
    ]
    rules += [f".c{i}{{fill:{color}}}" for i, color in enumerate(colors["classes"])]
    rules += [
        f".{tone}{{fill:{colors[tone]}}}" for tone in ("ink", "body", "muted", "date", "accent")
    ]
    # An outline keeps the small letters of the link buttons bright.
    rules += [f".button .c{i}{{stroke:{colors['classes'][i]};stroke-width:.4}}" for i in (0, 1, 4)]
    rules.append(f".dim{{fill:{colors['ink']};fill-opacity:.6}}")
    return "".join(rules)


def play(intro, loop, fps):
    """Return the stylesheet that shows ``intro`` frames once and then repeats ``loop`` frames.

    Each frame is visible for exactly its own slot. The first looping frame has the class
    ``still``. It is visible whenever no animation runs, which covers reduced motion and images
    that a browser has not started to animate because they are outside the window.
    """
    rules = [
        f"@keyframes loop{{0%{{visibility:visible}}{100 / loop!r}%,100%{{visibility:hidden}}}}",
        ".loop,.once{visibility:hidden}.still{visibility:visible}",
        f".loop{{animation:loop {loop / fps!r}s step-end infinite}}",
    ]
    if intro:
        # The second animation hides the still frame until the intro ends.
        rules += [
            "@keyframes once{0%{visibility:visible}100%{visibility:hidden}}",
            f".once{{animation:once {1 / fps!r}s step-end 1}}",
            "@keyframes wait{0%,100%{visibility:hidden}}",
            f".still{{animation:loop {loop / fps!r}s step-end infinite,wait {intro / fps!r}s}}",
        ]
    rules.append("@media(prefers-reduced-motion:reduce){.loop,.once,.cursor{animation:none}}")
    return "".join(rules)


def write_svg(path, theme, size, title, frames=(), intro=(), static="", fps=FPS):
    """Write one image. ``intro`` frames play once, then ``frames`` loop."""
    width, height = size
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}"><title>{escape(title)}</title>',
        f"<style>{style(theme)}</style>",
        '<g class="art">',
    ]
    for i, frame in enumerate([*intro, *frames]):
        # Without an intro, start one full loop early so that every frame already has its turn.
        delay = f"{(i if intro else i - len(frames)) / fps!r}s"
        if i < len(intro):
            attributes = 'class="once" visibility="hidden"'
        elif i > len(intro):
            attributes = 'class="loop" visibility="hidden"'
        else:
            attributes = 'class="loop still"'
            delay += ",0s"
        parts.append(f'<g {attributes} style="animation-delay:{delay}">{frame}</g>')
    parts.append(f"</g>{static}")
    if frames:
        # A browser starts an animation once it has read both the element and its rule. With the
        # rules last, all frames start together, even if the file arrives in pieces. Otherwise
        # later frames run behind, and two frames, or none, are visible at some moments.
        parts.append(f"<style>{play(len(intro), len(frames), fps)}</style>")
    parts.append("</svg>\n")
    path.write_text("".join(parts), encoding="utf-8")
