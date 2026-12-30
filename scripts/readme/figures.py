"""The Bark and ParkiWell figures: a Scottish terrier and a tracked arm raise."""

import numpy as np

from ascii_art import CELL_H, CELL_W, LOOP, TAU, cells, shade
from scene3d import blend, box, camera_rays, capsule, march, normals, rotate_y

COLUMNS, ROWS = 56, 22
LIGHT = np.array([-0.45, 0.6, 0.66]) / np.linalg.norm([-0.45, 0.6, 0.66])


def view(surface, eye, target, width):
    """Return the points seen through each cell, whether they hit, their light, and their rim."""
    eye, rays = camera_rays(COLUMNS, ROWS, CELL_W, CELL_H, eye, target, width)
    points, hit = march(surface, eye, rays, steps=80, far=20, stride=0.85)
    normal = normals(surface, points)
    light = np.clip(normal @ LIGHT, 0, 1)
    rim = (1 - np.abs((normal * rays).sum(axis=1))) ** 3
    return points, hit, light, rim


def tone(brightness, hit, classes, marks, theme):
    """Return the characters and classes of a figure. ``marks`` are always solid ink.

    Dense characters look bright on the dark theme and shaded on the light one, so the
    light theme inverts the shading.
    """
    if theme == "light":
        value = np.clip(brightness, 0, 1)
        brightness = np.where(marks, 0.97, 0.9 - 0.5 * value)
        classes = np.where(marks | (value < 0.3), 0, np.where(value < 0.62, 1, 2))
    return shade(brightness, hit).reshape(ROWS, COLUMNS), classes.reshape(ROWS, COLUMNS)


def terrier(frame, theme):
    """Draw a terrier that turns its head and wags its tail."""
    angle = TAU * frame / LOOP
    body_turn, head_turn = 0.42 + 0.1 * np.sin(angle), 0.38 * np.sin(angle)
    wag = 0.32 * np.sin(4 * angle)
    neck = np.array([0.95, 0.9, 0])

    def surface(p):
        q = rotate_y(p, body_turn)
        body = capsule(q, (-0.95, 0.05, 0), (0.55, 0.08, 0), 0.47)
        body = blend(body, box(q, (-0.2, -0.38, 0), (0.85, 0.26, 0.36), 0.15), 0.2)
        for x in (-0.95, 0.55):
            for z in (-0.24, 0.24):
                leg = capsule(q, (x, -0.4, z), (x + 0.03, -1.02, z), 0.17, 0.19)
                body = np.minimum(body, leg)
        body = blend(body, capsule(q, (0.55, 0.25, 0), (0.95, 0.8, 0), 0.36, 0.3), 0.2)
        body = np.minimum(body, capsule(q, (-1.32, 0.2, 0), (-1.62, 0.98, wag), 0.15, 0.05))

        # The long muzzle, beard, and upright ears are what identify the breed.
        h = rotate_y(q - neck, head_turn)
        skull = box(h, (0.12, 0.08, 0), (0.36, 0.3, 0.27), 0.12)
        head = blend(skull, box(h, (0.62, -0.04, 0), (0.42, 0.17, 0.19), 0.08), 0.12)
        head = blend(head, box(h, (0.66, -0.32, 0), (0.26, 0.24, 0.15), 0.1), 0.1)
        for z in (0.17, -0.17):
            ear = capsule(h, (-0.08, 0.3, z), (-0.1, 0.78, z * 1.2), 0.13, 0.02)
            head = np.minimum(head, ear)
        return blend(body, head, 0.1)

    points, hit, light, rim = view(surface, (0, 0.3, 9), (-0.02, 0.12, 0), 4.7)
    h = rotate_y(rotate_y(points, body_turn) - neck, head_turn)
    eye = (np.hypot(h[:, 0] - 0.34, h[:, 1] - 0.2) < 0.1) & (h[:, 2] > 0.1)
    nose = (h[:, 0] > 0.98) & (h[:, 1] > -0.04)
    marks = hit & (eye | nose)
    brightness = np.where(marks, 0, 0.1 + 0.75 * light**1.2 + 0.25 * rim)
    classes = np.where(light > 0.8, 0, np.where(light > 0.4, 1, 2))
    return cells(*tone(brightness, hit, classes, marks, theme), x=6, y=14)


BONES = (
    *(("left shoulder", "right shoulder"), ("left hip", "right hip")),
    *(("left shoulder", "left elbow"), ("left elbow", "left wrist")),
    *(("right shoulder", "right elbow"), ("right elbow", "right wrist")),
    *(("left shoulder", "left hip"), ("right shoulder", "right hip")),
    *(("left hip", "left knee"), ("left knee", "left ankle")),
    *(("right hip", "right knee"), ("right knee", "right ankle")),
)


def skeleton(frame):
    """Return the joint positions and the arm angle, in radians, for one frame."""
    phase = TAU * frame / LOOP
    arm = np.radians(-72 + 146 * (0.5 - 0.5 * np.cos(phase)))
    bend = 0.12 * np.sin(phase)
    joints = {}
    for side, s in (("left", -1), ("right", 1)):
        elbow_x = s * (0.36 + 0.5 * np.cos(arm - bend))
        elbow_y = 0.8 + 0.5 * np.sin(arm - bend)
        wrist_x = elbow_x + s * 0.48 * np.cos(arm + bend)
        wrist_y = elbow_y + 0.48 * np.sin(arm + bend)
        joints[f"{side} shoulder"] = (s * 0.36, 0.8, 0)
        joints[f"{side} elbow"] = (elbow_x, elbow_y, 0.1)
        joints[f"{side} wrist"] = (wrist_x, wrist_y, 0.15)
        joints[f"{side} hip"] = (s * 0.21, -0.12, 0)
        joints[f"{side} knee"] = (s * 0.27, -0.78, 0.06)
        joints[f"{side} ankle"] = (s * 0.3, -1.42, 0)
    return joints, arm


def arm_raise(frame, theme):
    """Draw a figure raising its arms, with its joints marked and its range of motion traced."""
    joints, arm = skeleton(frame)
    head = np.array([0, 1.3, 0])
    center_y, view_width = 0.32, 4.75

    def surface(p):
        limbs = [capsule(p, joints[a], joints[b], 0.1) for a, b in BONES]
        return np.minimum(np.linalg.norm(p - head, axis=1) - 0.27, np.min(limbs, axis=0))

    eye, target = (0, center_y, 9), (0, center_y, 0)
    points, hit, light, _ = view(surface, eye, target, view_width)
    offsets = [np.hypot(points[:, 0] - x, points[:, 1] - y) for x, y, _ in joints.values()]
    marks = hit & (np.min(offsets, axis=0) < 0.115)
    brightness = np.where(marks, 0.97, 0.16 + 0.5 * light)
    classes = np.where(marks, 0, np.where(light > 0.5, 1, 2))
    characters, classes = tone(brightness, hit, classes, marks, theme)

    # Trace the full arc on both sides and fill it up to the current arm angle.
    view_height = view_width * (ROWS * CELL_H) / (COLUMNS * CELL_W)
    for side in (-1, 1):
        for angle in np.radians(np.arange(-72, 75, 3.2)):
            x = side * (0.36 + 1.22 * np.cos(angle))
            y = 0.8 + 1.22 * np.sin(angle) - center_y
            row = int((0.5 - y / view_height) * ROWS)
            column = int((x / view_width + 0.5) * COLUMNS)
            if 0 <= row < ROWS and 0 <= column < COLUMNS and characters[row, column] == " ":
                reached = angle <= arm
                characters[row, column] = "+" if reached else "·"
                classes[row, column] = 1 if reached else 3
    return cells(characters, classes, x=6, y=14)
