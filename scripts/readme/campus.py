"""The CMUMaps figure: Carnegie Mellon's central campus with a walking route.

Footprints and floor counts come from the CMUMaps pipeline output in ``data/campus.json``.
Map data © OpenStreetMap contributors.
"""

import functools
import heapq
import json

import numpy as np
from PIL import Image, ImageDraw

from ascii_art import DATA, LOOP, TAU, cells, noise, shade

COLUMNS, ROWS = 80, 32
WIDTH, HEIGHT = 3.36, 6.1

# View center and width in meters, rotation that squares the buildings with the grid, and
# vertical foreshortening.
CENTER, SPAN = (-32, -150), 430
ROTATION, TILT = np.radians(16), 0.74
START, END = "Cohon University Center", "Hamerschlag Hall"


def project(points, lift=0):
    """Convert meters to (column, row) positions. ``lift`` raises them by whole rows."""
    p = np.atleast_2d(np.asarray(points, float)) - CENTER
    c, s = np.cos(ROTATION), np.sin(ROTATION)
    meters_per_pixel = SPAN / (COLUMNS * WIDTH)
    x = (c * p[:, 0] - s * p[:, 1]) / meters_per_pixel
    y = (s * p[:, 0] + c * p[:, 1]) * TILT / meters_per_pixel
    return np.stack([x / WIDTH + COLUMNS / 2, ROWS / 2 - y / HEIGHT - lift], axis=1)


def footprint(building, lift=0, detail=6):
    """Return the cells that a building mostly covers."""
    image = Image.new("L", (COLUMNS * detail, ROWS * detail))
    draw = ImageDraw.Draw(image)
    for ring in building["rings"]:
        draw.polygon([tuple(point) for point in project(ring, lift) * detail], fill=255)
    return np.asarray(image.resize((COLUMNS, ROWS), Image.BOX), float) / 255 > 0.55


def street_cells(street):
    image = Image.new("L", (COLUMNS * 2, ROWS * 2))
    points = [tuple(point) for point in project(street["line"]) * 2]
    ImageDraw.Draw(image).line(points, fill=255, width=1)
    return np.asarray(image.resize((COLUMNS, ROWS), Image.BOX)) > 40


def center_cell(building):
    column, row = project(np.concatenate([np.array(r) for r in building["rings"]])).mean(axis=0)
    return int(row), int(column)


def shortest_path(start, end, blocked, street):
    """Find a route with Dijkstra's algorithm.

    Streets are cheapest. Buildings cost enough that a route only crosses them to reach
    its two ends.
    """
    queue, cost, previous = [(0, start)], {start: 0}, {}
    while queue:
        so_far, here = heapq.heappop(queue)
        if here == end:
            break
        for dr, dc in ((r, c) for r in (-1, 0, 1) for c in (-1, 0, 1) if r or c):
            there = here[0] + dr, here[1] + dc
            if not (0 <= there[0] < ROWS and 0 <= there[1] < COLUMNS):
                continue
            weight = 12 if blocked[there] else 0.6 if street[there] else 1
            total = so_far + np.hypot(dr * HEIGHT, dc * WIDTH) * weight
            if total < cost.get(there, np.inf):
                cost[there], previous[there] = total, here
                heapq.heappush(queue, (total, there))
    path = [end]
    while path[-1] != start:
        path.append(previous[path[-1]])
    return path[::-1]


@functools.cache
def campus_map():
    """Return the roof index of each cell, the wall and street cells, the route, and its ends."""
    data = json.loads((DATA / "campus.json").read_text(encoding="utf-8"))
    street = np.zeros((ROWS, COLUMNS), bool)
    for line in data["streets"]:
        if line["rank"] <= 2:
            street |= street_cells(line)

    # Paint from far to near. Each roof is its footprint raised by the building's height, and
    # the walls fill the rows below it. A clear cell around each building separates neighbors.
    def nearest_edge(building):
        return max(project(ring)[:, 1].max() for ring in building["rings"])

    buildings = sorted(data["buildings"], key=nearest_edge)
    roof = np.full((ROWS, COLUMNS), -1)
    wall = np.zeros((ROWS, COLUMNS), bool)
    for index, building in enumerate(buildings):
        height = 1 + round(building["floors"] * 0.34)
        top = footprint(building, height)
        sides = np.any([footprint(building, lift) for lift in range(height)], axis=0)
        padded = np.pad(top | sides, 1)
        margin = padded[1:-1, :-2] | padded[1:-1, 2:] | padded[:-2, 1:-1]
        sides &= ~top
        roof[margin | sides] = -1
        wall[margin] = street[margin] = False
        wall[sides] = True
        roof[top], wall[top] = index, False

    names = [building["name"] for building in buildings]
    start, end = names.index(START), names.index(END)
    ends = center_cell(buildings[start]), center_cell(buildings[end])
    path = shortest_path(*ends, (roof >= 0) | wall, street)
    return roof, wall, street, [c for c in path if roof[c] < 0], (start, end), ends[1]


def campus(frame):
    """Draw one frame. The route walks to its destination, which then lights up."""
    roof, wall, street, path, (start, end), pin = campus_map()
    time = frame / LOOP
    walked = np.clip(time / 0.62, 0, 1)
    walked = walked * walked * (3 - 2 * walked)
    column, row = np.meshgrid(np.arange(COLUMNS), np.arange(ROWS))

    scan = np.exp(-(((column + row * 1.4 - (time * 190 - 35)) / 7) ** 2))
    brightness = np.where(street, 0.12, 0)
    brightness = np.where(roof >= 0, 0.5 + 0.12 * noise(roof, 7) + 0.12 * scan, brightness)
    classes = np.where(roof >= 0, 1, 3)
    brightness[roof == start], classes[roof == start] = 0.78, 0
    if 0.624 < time < 0.976:
        brightness[roof == end], classes[roof == end] = 0.95, 4
    characters = shade(brightness, brightness > 0)
    characters[wall] = "|"

    if time < 0.96:
        count = int(walked * len(path))
        for step, cell in enumerate(path[:count]):
            leading = count - step <= 2 and walked < 1
            characters[cell] = "@" if leading else "+"
            classes[cell] = 4 if leading else 0
    characters[:, :2] = characters[:, -3:] = " "

    # The pin bobs by one row above its building.
    top = pin[0] - 5 - int(np.sin(TAU * time * 2) > 0)
    for dy, line in enumerate(("@@@", "@ @", "@@@", " @ ")):
        for dx, character in enumerate(line):
            cell = top + dy, pin[1] - 1 + dx
            characters[cell], classes[cell] = character, 0
    return cells(characters, classes, x=7, y=14, width=WIDTH, height=HEIGHT, group="fine")
