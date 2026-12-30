"""The contribution section: weekly totals drawn as one ridge."""

import datetime
import json

import numpy as np

from ascii_art import LOOP, cells, label, noise, rule, shade, write_svg
from lettering import title

COLUMNS, ROWS = 218, 27
WIDTH, HEIGHT = 3.36, 6.6
LEFT, TOP, RIGHT = 75, 112, 808
BASE = TOP + ROWS * HEIGHT

# Heights follow a power curve. On a linear scale, one busy week flattens the others.
EXPONENT = 0.6
TICKS = (10, 25, 50, 100, 150, 200, 300, 500, 750, 1000)
MIN_TICK_GAP = 28


class Year:
    """Weekly totals from the ``contributionCalendar`` object of GitHub's GraphQL API."""

    def __init__(self, path):
        with open(path, encoding="utf-8") as file:
            user = json.load(file)["data"]["user"]
        calendar = user["contributionsCollection"]["contributionCalendar"]
        weeks = [week["contributionDays"] for week in calendar["weeks"]]
        self.total = calendar["totalContributions"]
        self.starts = [datetime.date.fromisoformat(days[0]["date"]) for days in weeks]
        self.counts = np.array([sum(d["contributionCount"] for d in days) for days in weeks])
        self.active_days = sum(d["contributionCount"] > 0 for days in weeks for d in days)
        self.peak = max(int(self.counts.max()), 1)

    def rows(self, count):
        """Return the height in rows for a weekly count."""
        return (count / self.peak) ** EXPONENT * (ROWS - 2) + 0.6

    def x(self, week):
        return LEFT + (week + 0.5) / len(self.counts) * COLUMNS * WIDTH


def ridge(year, frame):
    """Draw one frame: a bright crest over a fill that thins out towards the ground."""
    time = frame / LOOP
    column, row = np.arange(COLUMNS)[None], np.arange(ROWS)[:, None]

    # Ease between neighboring weeks, so the curve passes through every weekly total.
    weeks = len(year.counts)
    position = (column[0] + 0.5) / COLUMNS * weeks - 0.5
    before = np.clip(np.floor(position).astype(int), 0, weeks - 1)
    after = np.minimum(before + 1, weeks - 1)
    blend = np.clip(position - before, 0, 1)
    blend = blend * blend * (3 - 2 * blend)
    scaled = (year.counts / year.peak) ** EXPONENT
    level = (scaled[before] * (1 - blend) + scaled[after] * blend)[None]
    height = level * (ROWS - 2) + 0.6

    # Outline the ridge, including its steep sides, and fade the fill with depth.
    depth = height - (ROWS - 1 - row)
    inside = depth >= 0
    top = inside & (depth < 1)
    padded = np.pad(inside, ((0, 0), (1, 1)), mode="edge")
    crest = top | (inside & (~padded[:, :-2] | ~padded[:, 2:]))
    fill = inside & ~crest
    fade = np.clip(depth / np.maximum(height, 5), 0, 1)
    sweep = np.exp(-(((column / COLUMNS - (time * 1.5 - 0.25)) / 0.045) ** 2))
    body = 0.36 * (1 - fade) ** 1.8 + 0.05
    edge = np.where(top, 0.56 + 0.3 * level, 0.4 + 0.2 * level) + 0.3 * sweep
    brightness = np.where(crest, edge, np.where(fill, body * (1 + 0.9 * sweep), 0))
    visible = crest | (fill & (body >= 0.055 + 0.05 * noise(column, row, 2)))

    outline = np.where(sweep > 0.5, 4, np.where(top & (level > 0.45), 0, 1))
    classes = np.where(crest, outline, np.where(fade < 0.4, 2, 3))
    placement = {"x": LEFT, "y": TOP, "width": WIDTH, "height": HEIGHT, "group": "fine"}
    return cells(shade(brightness, visible), classes, **placement) + title("YEAR", frame, y=40)


def annotations(year):
    """Return the scale, month names, busiest week, and totals."""
    parts = [
        rule("M38 1H808", 0.22),
        rule(f"M{LEFT} {BASE + 3:.1f}H{RIGHT}", 0.35),
        label(38, 104, "per week", 10.5, "muted"),
        label(64, round(BASE + 6, 1), "0", 10.5, "muted", "end"),
    ]
    previous = BASE
    for tick in TICKS:
        y = BASE - year.rows(tick) * HEIGHT
        if tick <= year.peak and previous - y >= MIN_TICK_GAP:
            parts.append(rule(f"M{LEFT} {y:.1f}H{RIGHT}", 0.13))
            parts.append(label(64, round(y + 3.5, 1), str(tick), 10.5, "muted", "end"))
            previous = y

    # Name a month at its first full week, unless the names would collide.
    month, last_x = None, -99
    for week, start in enumerate(year.starts):
        if start.day > 7:
            continue
        x = year.x(week)
        if start.month != month and x - last_x > 50 and x < 790:
            name = start.strftime("%b")
            parts.append(label(round(x, 1), round(BASE + 22, 1), name, 11, "muted", "middle"))
            last_x = x
        month = start.month

    # Place the note on the side of the peak that has room for it.
    week = int(year.counts.argmax())
    x, side = year.x(week), 1 if year.x(week) < 560 else -1
    note = f"{year.peak} in one week, {year.starts[week]:%B}"
    anchor = "start" if side > 0 else "end"
    parts.append(rule(f"M{x + 8 * side:.1f} {TOP + 22}h{16 * side}", 0.6))
    parts.append(label(round(x + 30 * side, 1), TOP + 26, note, 11.5, "body", anchor))

    parts.append(label(RIGHT, 56, f"{year.total:,} contributions", 15, "ink", "end"))
    days = f"across {year.active_days} days in the last year"
    parts.append(label(RIGHT, 78, days, 12.5, "body", "end"))
    return "".join(parts)


def build(contributions, output, themes):
    year = Year(contributions)
    frames = [ridge(year, frame) for frame in range(LOOP)]
    text = f"{year.total:,} contributions in the last year"
    for theme in themes:
        path = output / f"year-{theme}.svg"
        write_svg(path, theme, (846, 344), text, frames, static=annotations(year))
