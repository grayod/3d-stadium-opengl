"""View-frustum planes and a sphere test, for skipping off-screen objects.

Planes are extracted from the combined view-projection matrix with the
Gribb-Hartmann method. A sphere is outside when it lies fully behind any one
plane, so the test is conservative: it never culls something visible.
"""


def planes_from_view_projection(matrix):
    """Return six (nx, ny, nz, d) planes, normals pointing inward."""
    rows = [[float(matrix[row][column]) for column in range(4)]
            for row in range(4)]
    x, y, z, w = rows

    def combine(sign, row):
        return tuple(sign * row[i] + w[i] for i in range(4))

    raw = (
        combine(1.0, x), combine(-1.0, x),      # left, right
        combine(1.0, y), combine(-1.0, y),      # bottom, top
        combine(1.0, z), combine(-1.0, z),      # near, far
    )
    planes = []
    for nx, ny, nz, d in raw:
        length = (nx * nx + ny * ny + nz * nz) ** 0.5
        if length < 1e-9:
            continue
        planes.append((nx / length, ny / length, nz / length, d / length))
    return tuple(planes)


def sphere_visible(planes, center, radius):
    """True when the sphere touches the frustum (or is inside it)."""
    cx, cy, cz = center
    for nx, ny, nz, d in planes:
        if nx * cx + ny * cy + nz * cz + d < -radius:
            return False
    return True
