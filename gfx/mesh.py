"""Vertex buffers and the flat geometry generators the world is made of.

Every mesh is interleaved position(3) / normal(3) / uv(2), drawn with
GL_TRIANGLES from a uint32 index buffer.
"""

import ctypes

import numpy as np
import OpenGL.GL as gl

FLOATS_PER_VERTEX = 8
BYTES_PER_VERTEX = FLOATS_PER_VERTEX * 4


class Mesh:
    """One VAO + VBO + EBO. Geometry is uploaded once and never touched."""

    def __init__(self, vertices, indices):
        self.index_count = len(indices)
        # Keep the CPU copies: the static batching pass merges objects by
        # transforming these arrays before they are uploaded for the last time.
        self.vertices = np.asarray(vertices, dtype=np.float32)
        self.indices = np.asarray(indices, dtype=np.uint32)
        vertex_data = self.vertices
        index_data = self.indices

        # Bounding sphere in model space, for frustum culling.
        if vertex_data.size:
            points = vertex_data.reshape(-1, FLOATS_PER_VERTEX)[:, :3]
            low = points.min(axis=0)
            high = points.max(axis=0)
            center = (low + high) * 0.5
            self.center = tuple(float(value) for value in center)
            self.radius = float(np.linalg.norm(points - center, axis=1).max())
        else:
            self.center = (0.0, 0.0, 0.0)
            self.radius = 0.0

        self.vao = gl.glGenVertexArrays(1)
        self.vbo = gl.glGenBuffers(1)
        self.ebo = gl.glGenBuffers(1)

        vertex_bytes = vertex_data.tobytes()
        index_bytes = index_data.tobytes()

        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, len(vertex_bytes), vertex_bytes,
                        gl.GL_STATIC_DRAW)
        gl.glBindBuffer(gl.GL_ELEMENT_ARRAY_BUFFER, self.ebo)
        gl.glBufferData(gl.GL_ELEMENT_ARRAY_BUFFER, len(index_bytes), index_bytes,
                        gl.GL_STATIC_DRAW)

        gl.glVertexAttribPointer(0, 3, gl.GL_FLOAT, gl.GL_FALSE, BYTES_PER_VERTEX,
                                 ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(0)
        gl.glVertexAttribPointer(1, 3, gl.GL_FLOAT, gl.GL_FALSE, BYTES_PER_VERTEX,
                                 ctypes.c_void_p(12))
        gl.glEnableVertexAttribArray(1)
        gl.glVertexAttribPointer(2, 2, gl.GL_FLOAT, gl.GL_FALSE, BYTES_PER_VERTEX,
                                 ctypes.c_void_p(24))
        gl.glEnableVertexAttribArray(2)
        gl.glBindVertexArray(0)

    def draw(self):
        gl.glBindVertexArray(self.vao)
        gl.glDrawElements(gl.GL_TRIANGLES, self.index_count, gl.GL_UNSIGNED_INT, None)


class InstancedMesh(Mesh):
    """One mesh repeated N times with a per-instance mat4."""

    def __init__(self, vertices, indices, instances):
        super().__init__(vertices, indices)
        self.instance_count = len(instances)
        self.instance_vbo = gl.glGenBuffers(1)

        # Matrices arrive row-major (translation in the last column, as
        # everywhere else in the project). A vertex attribute is read as one
        # matrix *column*, so transpose first: memory then holds column 0,
        # column 1, ... exactly like Shader.set_mat4 does for uniforms.
        matrices = np.asarray(instances, dtype=np.float32)
        data = np.ascontiguousarray(matrices.transpose(0, 2, 1))

        # Bounds of every instance plus the local chair, so a whole stand can
        # be skipped when it is behind the camera.
        local_radius = self.radius
        if len(matrices):
            translations = matrices[:, :3, 3]
            low = translations.min(axis=0)
            high = translations.max(axis=0)
            center = (low + high) * 0.5
            spread = float(np.linalg.norm(translations - center, axis=1).max())
            self.center = tuple(float(value) for value in center)
            self.radius = spread + local_radius

        gl.glBindVertexArray(self.vao)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, self.instance_vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data.tobytes(),
                        gl.GL_STATIC_DRAW)
        for column in range(4):
            location = 3 + column
            gl.glVertexAttribPointer(location, 4, gl.GL_FLOAT, gl.GL_FALSE,
                                     16 * 4, ctypes.c_void_p(column * 16))
            gl.glEnableVertexAttribArray(location)
            gl.glVertexAttribDivisor(location, 1)
        gl.glBindVertexArray(0)

    def draw(self):
        gl.glBindVertexArray(self.vao)
        gl.glDrawElementsInstanced(gl.GL_TRIANGLES, self.index_count,
                                   gl.GL_UNSIGNED_INT, None,
                                   self.instance_count)
        gl.glBindVertexArray(0)


class SkinnedMesh(Mesh):
    """A mesh with bone indices (3) and weights (4) for GPU skinning."""

    def __init__(self, vertices, indices, joints, weights):
        super().__init__(vertices, indices)
        self.joints = np.asarray(joints, dtype=np.float32)
        self.weights = np.asarray(weights, dtype=np.float32)

        gl.glBindVertexArray(self.vao)
        self.joints_vbo = self._attribute_buffer(self.joints, 3)
        self.weights_vbo = self._attribute_buffer(self.weights, 4)
        gl.glBindVertexArray(0)

    def _attribute_buffer(self, data, location):
        vbo = gl.glGenBuffers(1)
        gl.glBindBuffer(gl.GL_ARRAY_BUFFER, vbo)
        gl.glBufferData(gl.GL_ARRAY_BUFFER, data.nbytes, data.tobytes(),
                        gl.GL_STATIC_DRAW)
        gl.glVertexAttribPointer(location, 4, gl.GL_FLOAT, gl.GL_FALSE,
                                4 * 4, ctypes.c_void_p(0))
        gl.glEnableVertexAttribArray(location)
        return vbo


class QuadBuilder:
    """Accumulates quads so several pieces can become one draw call."""

    def __init__(self):
        self._vertices = []
        self._indices = []
        self.cut = None             # optional predicate(corners) -> bool

    def quad(self, corners, normal=None, uv_repeat=(1.0, 1.0)):
        if self.cut is not None and self.cut(corners):
            return

        if normal is None:
            normal = quad_normal(corners)

        base = len(self._vertices) // FLOATS_PER_VERTEX
        repeat_u, repeat_v = uv_repeat
        texcoords = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

        for corner, (u, v) in zip(corners, texcoords):
            self._vertices.extend((
                float(corner[0]), float(corner[1]), float(corner[2]),
                float(normal[0]), float(normal[1]), float(normal[2]),
                u * repeat_u, v * repeat_v,
            ))
        self._indices.extend((base, base + 1, base + 2, base, base + 2, base + 3))

    def mesh(self):
        return Mesh(self._vertices, self._indices)


def quad_normal(corners):
    """Newell's method: the normal of a planar quad, whatever its winding."""
    nx = ny = nz = 0.0
    count = len(corners)
    for index, (x, y, z) in enumerate(corners):
        next_x, next_y, next_z = corners[(index + 1) % count]
        nx += (y - next_y) * (z + next_z)
        ny += (z - next_z) * (x + next_x)
        nz += (x - next_x) * (y + next_y)

    length = float(np.sqrt(nx * nx + ny * ny + nz * nz))
    if length < 1e-9:
        return (0.0, 1.0, 0.0)
    return (nx / length, ny / length, nz / length)


def make_plane(center, size, uv_tile=None):
    """Horizontal quad. uv_tile is metres per texture repeat (None = 1x1)."""
    cx, cy, cz = center
    sx, sz = size
    hx, hz = sx * 0.5, sz * 0.5

    corners = (
        (cx - hx, cy, cz - hz),
        (cx + hx, cy, cz - hz),
        (cx + hx, cy, cz + hz),
        (cx - hx, cy, cz + hz),
    )
    repeat = (1.0, 1.0) if uv_tile is None else (sx / uv_tile, sz / uv_tile)

    builder = QuadBuilder()
    builder.quad(corners, (0.0, 1.0, 0.0), repeat)
    return builder.mesh()


def make_quad(corners, normal, uv_repeat=(1.0, 1.0)):
    builder = QuadBuilder()
    builder.quad(corners, normal, uv_repeat)
    return builder.mesh()


def make_sphere(radius, stacks=18, slices=28):
    """UV sphere with smooth normals, for the football."""
    vertices = []
    indices = []
    for stack in range(stacks + 1):
        v = stack / stacks
        phi = v * np.pi
        y = np.cos(phi) * radius
        ring = np.sin(phi) * radius
        for slice_index in range(slices + 1):
            u = slice_index / slices
            theta = u * 2.0 * np.pi
            x = np.cos(theta) * ring
            z = np.sin(theta) * ring
            normal = (x / radius, y / radius, z / radius)
            vertices.extend((x, y, z, *normal, u, 1.0 - v))

    row = slices + 1
    for stack in range(stacks):
        for slice_index in range(slices):
            a = stack * row + slice_index
            b = a + row
            indices.extend((a, b, a + 1, a + 1, b, b + 1))
    return Mesh(vertices, indices)


def make_box(center, size, uv_tile=None):
    """Axis-aligned box; uv_tile is metres per texture repeat."""
    builder = QuadBuilder()
    add_box(builder, center, size, uv_tile)
    return builder.mesh()


def add_box(builder, center, size, uv_tile=None):
    """Append an axis-aligned box to an existing builder."""
    cx, cy, cz = center
    hx, hy, hz = size[0] * 0.5, size[1] * 0.5, size[2] * 0.5
    x0, x1 = cx - hx, cx + hx
    y0, y1 = cy - hy, cy + hy
    z0, z1 = cz - hz, cz + hz

    if uv_tile is None:
        tile_x = tile_y = 1.0
    else:
        tile_x, tile_y = uv_tile

    builder.quad(((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),
                 (0.0, -1.0, 0.0), (size[0] / tile_x, size[2] / tile_y))
    builder.quad(((x0, y1, z0), (x0, y1, z1), (x1, y1, z1), (x1, y1, z0)),
                 (0.0, 1.0, 0.0), (size[0] / tile_x, size[2] / tile_y))
    builder.quad(((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0)),
                 (-1.0, 0.0, 0.0), (size[2] / tile_x, size[1] / tile_y))
    builder.quad(((x1, y0, z0), (x1, y0, z1), (x1, y1, z1), (x1, y1, z0)),
                 (1.0, 0.0, 0.0), (size[2] / tile_x, size[1] / tile_y))
    builder.quad(((x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)),
                 (0.0, 0.0, -1.0), (size[0] / tile_x, size[1] / tile_y))
    builder.quad(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),
                 (0.0, 0.0, 1.0), (size[0] / tile_x, size[1] / tile_y))


BOX_FACES = (
    ((1.0, 0.0, 0.0), ((1, -1, -1), (1, -1, 1), (1, 1, 1), (1, 1, -1))),
    ((-1.0, 0.0, 0.0), ((-1, -1, -1), (-1, 1, -1), (-1, 1, 1), (-1, -1, 1))),
    ((0.0, 1.0, 0.0), ((-1, 1, -1), (1, 1, -1), (1, 1, 1), (-1, 1, 1))),
    ((0.0, -1.0, 0.0), ((-1, -1, -1), (-1, -1, 1), (1, -1, 1), (1, -1, -1))),
    ((0.0, 0.0, 1.0), ((-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))),
    ((0.0, 0.0, -1.0), ((-1, -1, -1), (-1, 1, -1), (1, 1, -1), (1, -1, -1))),
)


def make_boxes(centers, size):
    """Thousands of identical boxes in one mesh, generated with numpy.

    Used for the seats: 20k+ individual boxes would be far too slow as Python
    loops, so the whole block is built as flat arrays and uploaded once.
    `size` is either one (3,) size or an (N, 3) array for oriented boxes.
    """
    centers = np.asarray(centers, dtype=np.float32).reshape(-1, 3)
    sizes = np.asarray(size, dtype=np.float32)
    if sizes.ndim == 1:
        sizes = np.broadcast_to(sizes, centers.shape)
    half = (sizes * 0.5)[:, None, :]
    count = len(centers)

    vertices = np.empty((count, 24, FLOATS_PER_VERTEX), dtype=np.float32)
    texcoords = np.array(((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)),
                         dtype=np.float32)

    for face_index, (normal, corners) in enumerate(BOX_FACES):
        signs = np.asarray(corners, dtype=np.float32)
        start = face_index * 4
        vertices[:, start:start + 4, 0:3] = centers[:, None, :] + signs[None, :, :] * half
        vertices[:, start:start + 4, 3:6] = np.asarray(normal, dtype=np.float32)
        vertices[:, start:start + 4, 6:8] = texcoords

    quad = np.array((0, 1, 2, 0, 2, 3), dtype=np.uint32)
    offsets = (np.arange(count, dtype=np.uint32) * 24)[:, None]
    indices = np.empty((count, 36), dtype=np.uint32)
    for face_index in range(6):
        start = face_index * 6
        indices[:, start:start + 6] = offsets + face_index * 4 + quad

    return Mesh(vertices.reshape(-1, FLOATS_PER_VERTEX), indices.ravel())



def add_ground_line(builder, x0, z0, x1, z1, width, y):
    """Paint a flat line on the ground between two points."""
    dx, dz = x1 - x0, z1 - z0
    length = float(np.hypot(dx, dz))
    if length < 1e-6:
        return
    ox = -dz / length * width * 0.5
    oz = dx / length * width * 0.5
    builder.quad((
        (x0 + ox, y, z0 + oz),
        (x1 + ox, y, z1 + oz),
        (x1 - ox, y, z1 - oz),
        (x0 - ox, y, z0 - oz),
    ), (0.0, 1.0, 0.0))


def add_ground_ring(builder, cx, cz, radius, width, y, segments=72):
    """Flat annulus, used for the centre circle and the centre spot."""
    add_ground_arc(builder, cx, cz, radius, width, y,
                   0.0, 2.0 * np.pi, segments)


def add_ground_arc(builder, cx, cz, radius, width, y,
                   start_angle, end_angle, segments=24):
    """Flat annulus sector, used for the penalty arc outside the box."""
    inner = radius - width * 0.5
    outer = radius + width * 0.5
    span = end_angle - start_angle
    for i in range(segments):
        a0 = start_angle + span * i / segments
        a1 = start_angle + span * (i + 1) / segments
        c0, s0 = np.cos(a0), np.sin(a0)
        c1, s1 = np.cos(a1), np.sin(a1)
        builder.quad((
            (cx + inner * c0, y, cz + inner * s0),
            (cx + outer * c0, y, cz + outer * s0),
            (cx + outer * c1, y, cz + outer * s1),
            (cx + inner * c1, y, cz + inner * s1),
        ), (0.0, 1.0, 0.0))


def create_empty_vao():
    """Core profile still needs a VAO bound for the fullscreen sky triangle."""
    return gl.glGenVertexArrays(1)

