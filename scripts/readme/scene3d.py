"""A small ray marcher for scenes described by signed distance functions.

A distance function takes an (n, 3) array of points and returns the distance from each
point to the nearest surface, negative inside.
"""

import numpy as np


def capsule(p, start, end, radius, end_radius=None):
    start, end = np.array(start, float), np.array(end, float)
    end_radius = radius if end_radius is None else end_radius
    axis = end - start
    along = np.clip(((p - start) @ axis) / (axis @ axis), 0, 1)
    distance = np.linalg.norm(p - start - along[:, None] * axis, axis=1)
    return distance - (radius + (end_radius - radius) * along)


def box(p, center, half_size, rounding=0.0):
    q = np.abs(p - np.array(center, float)) - np.array(half_size, float) + rounding
    outside = np.linalg.norm(np.maximum(q, 0), axis=1)
    return outside + np.minimum(q.max(axis=1), 0) - rounding


def blend(a, b, radius):
    """Join two shapes with a smooth seam."""
    overlap = np.maximum(radius - np.abs(a - b), 0) / radius
    return np.minimum(a, b) - overlap * overlap * radius * 0.25


def rotate_y(p, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * p[:, 0] + s * p[:, 2], p[:, 1], -s * p[:, 0] + c * p[:, 2]], axis=1)


def camera_rays(columns, rows, cell_width, cell_height, eye, target, width):
    """Return the eye and one direction per cell.

    ``width`` is the width of the view, in world units, at the target's distance.
    """
    eye, target = np.array(eye, float), np.array(target, float)
    distance = np.linalg.norm(target - eye)
    forward = (target - eye) / distance
    right = np.cross(forward, [0, 1, 0])
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    height = width * (rows * cell_height) / (columns * cell_width)
    x = ((np.arange(columns) + 0.5) / columns - 0.5) * width
    y = (0.5 - (np.arange(rows) + 0.5) / rows) * height
    grid_x, grid_y = np.meshgrid(x, y)
    rays = forward * distance + grid_x.reshape(-1, 1) * right + grid_y.reshape(-1, 1) * up
    return eye, rays / np.linalg.norm(rays, axis=1)[:, None]


def march(surface, eye, rays, steps, far, stride):
    """Return where each ray stops and whether it hit the surface.

    ``stride`` below 1 shortens each step, which keeps rays from passing through shapes
    whose distance is only approximate.
    """
    travelled = np.zeros(len(rays))
    hit = np.zeros(len(rays), bool)
    active = np.arange(len(rays))
    for _ in range(steps):
        distance = surface(eye + rays[active] * travelled[active, None])
        done = distance < 0.004 * np.maximum(travelled[active], 1) * 1.2
        hit[active[done]] = True
        travelled[active] += np.where(done, 0, distance * stride)
        active = active[~done & (travelled[active] < far)]
        if not len(active):
            break
    return eye + rays * travelled[:, None], hit


def normals(surface, p, step=0.01):
    offsets = np.eye(3) * step
    gradient = np.stack([surface(p + o) - surface(p - o) for o in offsets], axis=1)
    return gradient / (np.linalg.norm(gradient, axis=1)[:, None] + 1e-9)
