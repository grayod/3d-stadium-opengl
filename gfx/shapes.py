"""Procedural rings and polygons that are not boxes or single quads.

The stadium shell and the island deck are both superellipses: rounded
rectangles with a controllable corner tightness. Everything here works in the
X/Z plane, so a "ring" is a closed loop of (x, z) points.
"""

import math

import numpy as np

from gfx.mesh import FLOATS_PER_VERTEX, Mesh


def superellipse(angle, half_x, half_z, exponent):
    """One point on |x/a|^n + |z/b|^n = 1, at parameter `angle`."""
    cosine, sine = math.cos(angle), math.sin(angle)
    x = math.copysign(abs(cosine) ** (2.0 / exponent), cosine) * half_x
    z = math.copysign(abs(sine) ** (2.0 / exponent), sine) * half_z
    return x, z


def resample_closed(points, segments):
    """`segments` points spaced evenly by arc length around a closed outline."""
    points = np.asarray(points, dtype=np.float64)
    count = len(points)
    if count == 0:
        return points

    following = np.roll(points, -1, axis=0)
    steps = np.linalg.norm(following - points, axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(steps)])
    total = float(cumulative[-1])
    if total <= 1e-9:
        return np.repeat(points[:1], segments, axis=0)

    targets = np.linspace(0.0, total, int(segments), endpoint=False)
    index = np.clip(np.searchsorted(cumulative, targets, side="right") - 1,
                    0, count - 1)
    fraction = (targets - cumulative[index]) / np.maximum(steps[index], 1e-9)
    return points[index] + (following[index] - points[index]) * fraction[:, None]


def rounded_rectangle_ring(half_x, half_z, radius, side_segments,
                           end_segments, corner_segments):
    """Points on a rounded rectangle, offset rings sharing every index.

    Unlike a superellipse, the corners bulge *outward* from the rectangle, so
    offsetting a ring by one metre keeps the same corner centres. Every ring of
    a bowl is built with the same counts, which makes point i of one ring line
    up with point i of the next: treads become radial quads instead of skewed
    ones.
    """
    radius = max(0.0, min(radius, min(half_x, half_z)))
    corner_x = half_x - radius
    corner_z = half_z - radius
    quarter = math.pi * 0.5
    points = []

    def straight(x0, z0, x1, z1, count):
        for step in range(count):
            t = step / count
            points.append((x0 + (x1 - x0) * t, z0 + (z1 - z0) * t))

    def arc(centre_x, centre_z, start):
        for step in range(corner_segments):
            angle = start + quarter * step / corner_segments
            points.append((centre_x + radius * math.cos(angle),
                           centre_z + radius * math.sin(angle)))

    straight(half_x, -corner_z, half_x, corner_z, side_segments)
    arc(corner_x, corner_z, 0.0)
    straight(corner_x, half_z, -corner_x, half_z, end_segments)
    arc(-corner_x, corner_z, quarter)
    straight(-half_x, corner_z, -half_x, -corner_z, side_segments)
    arc(-corner_x, -corner_z, 2.0 * quarter)
    straight(-corner_x, -half_z, corner_x, -half_z, end_segments)
    arc(corner_x, -corner_z, 3.0 * quarter)
    return np.asarray(points, dtype=np.float64)


def perimeter_ring(half_x, half_z, exponent, segments, twist_degrees=0.0,
                   phase=0.0):
    """`segments` points spaced evenly by arc length around a superellipse.

    The parameter angle bunches points at the corners, so the shape is first
    sampled densely and then resampled by distance. Mullions and railing posts
    therefore keep the same real-world spacing all the way round. `phase`
    rotates where index zero sits, which keeps the entrance opening away from
    the seam in the point array.
    """
    dense_count = max(2048, segments * 8)
    angles = phase + np.linspace(0.0, 2.0 * math.pi, dense_count, endpoint=False)
    dense = np.array([superellipse(a, half_x, half_z, exponent) for a in angles])
    points = resample_closed(dense, segments)

    if twist_degrees:
        angle = math.radians(twist_degrees)
        cosine, sine = math.cos(angle), math.sin(angle)
        x = points[:, 0] * cosine - points[:, 1] * sine
        z = points[:, 0] * sine + points[:, 1] * cosine
        points = np.column_stack([x, z])

    return points


def ring_length(points, closed=True):
    """Perimeter of a ring of (x, z) points."""
    if closed:
        following = np.roll(points, -1, axis=0)
    else:
        following = points[1:]
        points = points[:-1]
    return float(np.sum(np.linalg.norm(following - points, axis=1)))


def make_ground_polygon(points, y, tile):
    """A convex (x, z) polygon as a triangle fan with world-space UVs."""
    count = len(points)
    vertices = np.empty((count + 1, FLOATS_PER_VERTEX), dtype=np.float32)
    vertices[:, 0] = 0.0
    vertices[:, 1] = y
    vertices[:, 2] = 0.0
    vertices[1:, 0] = points[:, 0]
    vertices[1:, 2] = points[:, 1]
    vertices[:, 3:6] = (0.0, 1.0, 0.0)
    vertices[:, 6] = vertices[:, 0] / tile
    vertices[:, 7] = vertices[:, 2] / tile

    indices = []
    for index in range(count):
        indices.extend((0, 1 + index, 1 + (index + 1) % count))
    return Mesh(vertices, indices)
