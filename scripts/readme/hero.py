"""The hero: the name over a stylized Pittsburgh riverfront.

The dark theme shows the scene at night and the light theme shows it in the morning.
"""

import functools
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_closing, binary_dilation, binary_opening, distance_transform_edt
from scipy.ndimage import label as connected_regions
from scipy.special import ndtr

import content
from ascii_art import CELL_H, CELL_W, SCENERY, TAU, cells, font_bytes, label, noise, shade
from scene3d import camera_rays, march, normals

COLUMNS, ROWS = 176, 51
FRAMES, INTRO = 64, 14
# The shortest time, in frames, that a cell of the name stays on or off.
HOLD = 6
# The number of steps between invisible and full strength at the edges of the scene.
FADE_LEVELS = 10
SIZE = (846, ROWS * CELL_H)
X, Y = np.meshgrid(np.arange(COLUMNS), np.arange(ROWS))

# The name is rendered in a view of its own, so its size does not depend on the scene.
NAME_ROWS = 48
LINE_HEIGHT = 2.35

WATERLINE = 38
BRIDGE_END = 98
MOON_X, MOON_Y, MOON_RADIUS = 143, 11.5, 80

# Left column, width, height in rows, and roof.
BUILDINGS = (
    (97, 7, 7, "flat"),
    (105, 6, 11, "step"),
    (112, 9, 9, "flat"),
    (120, 8, 17, "spires"),
    (129, 7, 12, "flat"),
    (135, 11, 21, "flat"),
    (147, 7, 14, "mast"),
    (153, 9, 18, "step"),
    (163, 7, 11, "flat"),
)
DISTANT_BUILDINGS = (
    *((92, 10, 4), (101, 9, 8), (109, 8, 13), (117, 7, 11)),
    *((127, 6, 16), (144, 8, 17), (158, 8, 14)),
)
BIRDS = ((112, 5), (118, 7), (107, 8), (165, 24), (98, 20))
# Rows of the boat, bottom row last. "~" marks cells that show the water behind it.
BOAT = ("~~~~|\\", "~~~~|_\\", "~~__|____", "~\\_______/")


class Canvas:
    """A grid of characters and color classes that later layers paint over."""

    def __init__(self):
        self.characters = np.full((ROWS, COLUMNS), " ")
        self.classes = np.full((ROWS, COLUMNS), 3)

    def tone(self, brightness, mask, classes):
        """Paint a shaded area. Cells that shade to nothing keep what is behind them."""
        characters = shade(brightness, mask)
        mask = mask & (characters != " ")
        self.characters[mask] = characters[mask]
        self.classes[mask] = np.broadcast_to(classes, mask.shape)[mask]

    def text(self, row, column, text, color):
        for x, character in enumerate(text, column):
            if 0 <= row < ROWS and 0 <= x < COLUMNS and character != "~":
                self.characters[row, x] = character
                self.classes[row, x] = color

    def fill(self, mask, character, color):
        self.characters[mask] = character
        self.classes[mask] = color


@functools.cache
def distance_field(text):
    """Return the signed distance to the outline of a word, and its scale in world units."""
    font = ImageFont.truetype(io.BytesIO(font_bytes(800)), 200)
    margin = 40
    image = Image.new("L", (int(font.getlength(text)) + 2 * margin, 280))
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text((margin - left, margin - top), text, font=font, fill=255)
    size = int(right - left) + 2 * margin, int(bottom - top) + 2 * margin
    inside = np.asarray(image.crop((0, 0, *size))) > 127
    scale = LINE_HEIGHT / (size[1] - 2 * margin)
    return (distance_transform_edt(~inside) - distance_transform_edt(inside)) * scale, scale


def word(p, text, left, top, half_depth=0.2):
    """Return the distance to a word carved from a slab that faces the camera."""
    field, scale = distance_field(text)
    rows, columns = field.shape
    u, v = (p[:, 0] - left) / scale + 40, (top - p[:, 1]) / scale + 40
    x, y = np.clip(u, 0, columns - 1.01), np.clip(v, 0, rows - 1.01)
    i, j = x.astype(int), y.astype(int)
    fx, fy = x - i, y - j
    upper = field[j, i] * (1 - fx) + field[j, i + 1] * fx
    lower = field[j + 1, i] * (1 - fx) + field[j + 1, i + 1] * fx
    flat = upper * (1 - fy) + lower * fy + np.hypot(u - x, v - y) * scale * 0.7
    depth = np.abs(p[:, 2]) - half_depth
    inside = np.minimum(np.maximum(flat, depth), 0)
    return inside + np.hypot(np.maximum(flat, 0), np.maximum(depth, 0))


def name(frame):
    """Return the cells of the name, those of its second line, and each cell's position.

    The camera sways slowly from side to side, once per loop.
    """
    angle = TAU * frame / FRAMES
    eye = 1.1 + 0.35 * np.sin(angle), 0.55 + 0.1 * np.cos(angle), 12
    eye, rays = camera_rays(COLUMNS, NAME_ROWS, CELL_W, CELL_H, eye, (0.1, -0.1, 0), 17.6)
    first, second = content.NAME

    def surface(p):
        return np.minimum(word(p, first, -7.7, 3.55), word(p, second, -7.7, 0.75))

    points, hit = march(surface, eye, rays, steps=80, far=26, stride=0.9)
    shape = NAME_ROWS, COLUMNS
    letters = (hit & (normals(surface, points)[:, 2] > 0.6)).reshape(shape)

    # Drop specks and lone cells, which come from sampling the edge of a stroke.
    regions, _ = connected_regions(letters, np.ones((3, 3)))
    letters &= np.bincount(regions.ravel())[regions] > 12
    padded = np.pad(letters, ((0, 0), (1, 1)))
    letters &= padded[:, :-2] | padded[:, 2:]

    # Measure positions where each ray crosses the plane of the name, so that every cell has one.
    plane = eye - rays * (eye[2] / rays[:, 2:])
    second_line = (plane[:, 1] < 1).reshape(shape)
    position = (plane[:, 0] + plane[:, 1] * 0.5).reshape(shape)
    below = ((0, ROWS - NAME_ROWS), (0, 0))
    return [np.pad(layer, below) for layer in (letters, second_line, position)]


def steady(letters):
    """Remove changes that last less than ``HOLD`` frames from a loop of letter cells.

    As the camera moves, cells along the edges of the letters gain and lose coverage. Without
    this, some of them would switch on and off quickly and look like flicker.
    """
    loop = np.concatenate([letters] * 3)
    span = np.ones((HOLD, 1, 1))
    loop = binary_closing(binary_opening(loop, span), span)
    return loop[len(letters) : 2 * len(letters)]


def draw_all(pool, theme_names):
    """Return the looping frames and the intro frames of every theme."""
    letters, second_lines, positions = map(
        np.array, zip(*pool.map(name, range(FRAMES)), strict=True)
    )
    letters = steady(letters)

    # Keep the area around the name empty. The second line is shorter than the first. The area
    # covers the name in all frames, so the scene around it does not change as the name moves.
    everywhere = letters.any(axis=0)
    rows = np.nonzero(everywhere.any(axis=1))[0]
    right = np.where(Y < rows[0] + 14, 104, 88)
    clear = (Y >= rows[0] - 1) & (Y <= rows[-1]) & (X >= 8) & (X < right)
    clear |= binary_dilation(everywhere, np.ones((3, 7)))

    names = list(zip(letters, second_lines, positions, strict=True))
    result = {}
    for theme in theme_names:
        jobs = [(i, theme, names[i % FRAMES], clear) for i in range(FRAMES + INTRO)]
        frames = pool.map(draw, jobs)
        result[theme] = frames[:FRAMES], frames[FRAMES:]
    return result


def paint_sky(canvas, time, theme):
    angle = TAU * time
    if theme == "dark":
        twinkle = (0.6 + 0.4 * np.sin(angle + noise(Y, X) * 6.3)) * noise(X, Y, 9)
        stars = (noise(X, Y) > 0.988) & (Y < WATERLINE - 3)
        canvas.tone(0.03 + 0.3 * twinkle, stars, 3)

    # The moon turns a third of the way around per loop. Its surface repeats at that angle.
    x, y = (X - MOON_X) * CELL_W / MOON_RADIUS, (Y - MOON_Y) * CELL_H / MOON_RADIUS
    radius = x * x + y * y
    disc, z = radius < 1, np.sqrt(np.clip(1 - radius, 0, 1))
    if theme == "dark":
        longitude, latitude = np.arctan2(x, z) + angle / 3, np.arcsin(np.clip(-y, -1, 1))
        surface = 0.5 + 0.25 * np.sin(3 * longitude + 1.5 * np.sin(2 * latitude + 1))
        surface += 0.25 * np.sin(5 * latitude + 2 * np.sin(3 * longitude))
        light = np.clip(x * 0.62 - y * 0.4 + z * 0.67, 0, 1)
        brightness = np.where(disc, 0.1 + light**0.8 * (0.5 + 0.38 * surface), 0)
    else:
        brightness = np.where(disc, 0.42 + 0.4 * (1 - radius), 0)
    core = 0 if theme == "dark" else 4
    canvas.tone(
        brightness, disc, np.where(brightness > 0.62, core, np.where(brightness > 0.3, 1, 2))
    )

    # Two cloud banks drift one full period per loop.
    for row, height, phase, start in ((8, 1.4, 0, 104), (15, 1.7, 2.1, 112)):
        u = TAU * X / 88 - angle + phase
        density = np.sin(u) + 0.5 * np.sin(2 * u + 1) + 0.25 * np.sin(5 * u + 2)
        density -= np.abs((Y - row) / height) * 1.1
        bank = (density > 0.25) & (X > start)
        canvas.tone(0.1 + 0.2 * np.clip(density, 0, 1.4), bank, np.where(density > 0.95, 2, 3))

    if theme == "light":
        for i, (column, row) in enumerate(BIRDS):
            wings = "\\/" if np.sin(angle * 2 + i * 1.7) > 0 else "--"
            canvas.text(row, column + int(round(1.5 * np.sin(angle + i))), wings, 0)


def paint_roof(canvas, row, column, width, roof):
    canvas.text(row, column, "_" * width, 1)
    middle = column + width // 2
    if roof == "step":
        canvas.text(row, column, "_|" + " " * (width - 4) + "|_", 2)
        canvas.text(row - 1, column + 2, "_" * (width - 4), 1)
    elif roof == "spires":
        canvas.text(row, column, ("/\\" * width)[:width], 1)
        canvas.text(row - 1, middle - 1, "/\\", 1)
    elif roof == "mast":
        for i in range(1, 5):
            canvas.text(row - i, middle, "|", 2)
        canvas.text(row - 5, middle, "@", 4)


def paint_skyline(canvas):
    for column, width, height in DISTANT_BUILDINGS:
        top = WATERLINE - height - 3
        area = (X >= column) & (X < column + width) & (Y >= top) & (Y < WATERLINE)
        walls = area & ((X == column) | (X == column + width - 1)) & (Y > top)
        canvas.characters[area] = " "
        canvas.fill(area & (Y == top), "_", 3)
        canvas.fill(walls, "|", 3)

    for index, (column, width, height, roof) in enumerate(BUILDINGS):
        top, right = WATERLINE - height, column + width - 1
        area = (X >= column) & (X <= right) & (Y >= top) & (Y < WATERLINE)
        canvas.characters[area] = " "
        for row in range(top, WATERLINE):
            canvas.text(row, column, "|", 2)
            canvas.text(row, right, "|", 2)
            if (row - top) % 2 == 0:
                continue
            # Half of the windows are lit.
            for x in range(column + 2, right - 1, 2):
                chance = noise(x, row, index)
                if chance > 0.5:
                    window = "#" if chance > 0.86 else "="
                    canvas.text(row, x, window, 4 if chance > 0.9 else 1)
        paint_roof(canvas, top - 1, column, width, roof)


def paint_bridge(canvas, time):
    """Paint the bridge under the name in the faintest tone, with headlights one step up."""
    for column in range(BRIDGE_END):
        phase = (column - 20) % 42 / 42
        rise = int(round(3 * (1 - 4 * phase * (1 - phase))))
        cable = "=" if rise in (0, 3) else "\\" if phase < 0.5 else "/"
        canvas.characters[WATERLINE - 3 : WATERLINE, column] = " "
        canvas.text(WATERLINE - 1 - rise, column, cable, 3)
        if (column - 20) % 42 < 2:
            for row in range(WATERLINE - 4, WATERLINE + 2):
                canvas.text(row, column, "#", 3)
    canvas.text(WATERLINE, 0, "=" * COLUMNS, 3)
    for i in range(12):
        right = int((i * 16 + time * 16) % 192) - 6
        left = int((i * 16 + 9 - time * 16) % 192) - 6
        for column, light in ((right, "@"), (left, "*")):
            if column < BRIDGE_END:
                canvas.text(WATERLINE, column, light, 2)


def paint_river(canvas, time):
    angle = TAU * time
    water = Y > WATERLINE + 1
    depth = np.maximum((Y - WATERLINE) / (ROWS - WATERLINE), 0)

    # Ripples on odd and even rows drift in opposite directions.
    direction = np.where(Y % 2, 1, -1)
    ripple = np.sin(X * 0.22 + Y * 2.1 + angle * direction)
    ripple += 0.6 * np.sin(X * 0.09 - Y * 1.3 + angle)
    canvas.tone(0.1 + 0.12 * np.clip(ripple - 0.6, 0, 1), water & (ripple > 0.95), 3)

    # The moon's path widens towards the viewer.
    offset = X - MOON_X + 1.6 * np.sin(Y * 1.4 + angle)
    path = np.exp(-((offset / (4 + depth * 13)) ** 2))
    glitter = 0.65 + 0.35 * np.sin(X * 0.8 + Y * 2.7 + angle)
    lit = water & (path * glitter > 0.42)
    canvas.tone(0.25 + 0.42 * path, lit, np.where(path > 0.8, 1, 2))

    # Window light reaches down from the skyline in broken streaks.
    streaks = water & ~lit & (X >= 97) & (depth < 0.62) & (noise(X // 2, 3, 1) > 0.74)
    streaks &= np.sin(Y * 1.9 + X + angle) > -0.2
    canvas.tone(0.2 * (1 - depth) + 0.05, streaks, 2)

    bottom, left = WATERLINE + 5 + int(np.sin(angle) > 0.4), 112
    for i, line in enumerate(BOAT):
        canvas.text(bottom - len(BOAT) + 1 + i, left, line, 0)
    canvas.text(bottom - 1, left + 1, "@", 4)


def draw(job):
    """Draw one frame. Frames past the end of the loop make up the intro."""
    frame, theme, (letters, second_line, position), clear = job
    time = frame % FRAMES / FRAMES
    canvas = Canvas()
    paint_sky(canvas, time, theme)
    paint_skyline(canvas)
    paint_bridge(canvas, time)
    paint_river(canvas, time)
    characters, classes = canvas.characters, canvas.classes + SCENERY

    characters[clear] = " "
    highlight = np.exp(-(((position + 16 - 34 * time) / 0.6) ** 2))

    # Thin the water out around the tagline.
    distance = np.maximum(np.abs(Y - 44.6) - 2.4, 0) * 0.9 + np.maximum(X - 84, 0) * 0.14
    quiet = noise(X, Y, 5) < np.clip(1.7 - distance, 0, 1)
    characters[quiet & (Y > WATERLINE + 1)] = " "

    characters[letters] = np.where(highlight > 0.5, "@", "%")[letters]
    classes[letters] = np.where(highlight > 0.5, 4, second_line)[letters]

    # In the intro, cells appear from left to right and pass through random characters.
    if frame >= FRAMES:
        elapsed = (frame - FRAMES + 1) / INTRO
        progress = (elapsed - X / COLUMNS * 0.55 - noise(X, Y, 3) * 0.3) / 0.15
        characters[progress <= 0] = " "
        forming = (progress > 0) & (progress < 1) & (characters != " ")
        characters[forming] = shade(noise(X, Y, frame) * 0.8, forming)[forming]
        classes[forming & letters] = 2

    # Only the scene fades out. The name stays at full strength.
    scene = np.where(letters, " ", characters)
    parts = []
    for level in range(1, FADE_LEVELS + 1):
        drawing = cells(np.where(fade() == level, scene, " "), classes)
        if drawing:
            parts.append(f'<g fill-opacity="{level / FADE_LEVELS:g}">{drawing}</g>')
    return "".join(parts) + cells(np.where(letters, characters, " "), classes)


@functools.cache
def fade():
    """Return the opacity level of each cell of the scene, from 0 to ``FADE_LEVELS``.

    The image has no frame, so the scene fades out towards the sides and the bottom. Each edge
    is a soft step that reaches half strength some way inside the image. Opacity levels take a
    fraction of the processor time that an SVG mask needs, because a mask is redrawn every frame.
    """
    width, height = SIZE
    x, y = (X + 0.5) * CELL_W, (Y + 0.5) * CELL_H
    side, bottom, softness = 64, 58, 30
    strength = ndtr((x - side) / softness) * ndtr((width - side - x) / softness)
    strength *= ndtr((height - bottom - y) / softness)
    return np.round(strength * FADE_LEVELS).astype(int)


def tagline():
    first, second = content.TAGLINE
    return label(38, 404, first, 15, "ink") + label(38, 428, second, 15)
