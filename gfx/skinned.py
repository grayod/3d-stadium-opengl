"""Skinned glTF character: mesh parts, skeleton, clips and pose sampling.

The base file holds one bind mesh + skeleton (from tools/prepare_mixamo.py);
each clip JSON holds only animation channels keyed by node name, so all
clips share the same skin. Matrices follow the project convention: row-major
math with the translation in the last column.

Clips are baked to a dense table of local transforms once, at load. Sampling
a pose per frame then becomes an array lookup instead of 156 Python keyframe
searches, which matters when two characters are animated every frame.
"""

import json
import os
from dataclasses import dataclass

import numpy as np

COMPONENTS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
COMPONENT = {5120: np.int8, 5121: np.uint8, 5122: np.int16,
             5123: np.uint16, 5125: np.uint32, 5126: np.float32}

BAKE_FPS = 60.0          # dense pose rate; nearest frame is plenty at 60
KEEP_ROOT_MOTION = False # Mixamo clips travel metres; actors stay anchored


# ---------------------------------------------------------------- containers
@dataclass(frozen=True)
class SkinnedPart:
    name: str
    vertices: np.ndarray       # (n, 8) position, normal, uv
    joints: np.ndarray         # (n, 4) float32 indices
    weights: np.ndarray        # (n, 4) float32, sum 1
    indices: np.ndarray
    albedo: str | None
    normal: str | None


@dataclass(frozen=True)
class Node:
    name: str
    children: tuple
    translation: np.ndarray
    rotation: np.ndarray       # xyzw
    scale: np.ndarray


@dataclass(frozen=True)
class Channel:
    node: int
    path: str
    interpolation: str
    times: np.ndarray
    values: np.ndarray


@dataclass(frozen=True)
class Clip:
    """One animation, baked to a dense table at BAKE_FPS."""
    name: str
    duration: float
    fps: float
    translation_nodes: np.ndarray
    translations: np.ndarray    # (frames, len(nodes), 3)
    rotation_nodes: np.ndarray
    rotations: np.ndarray       # (frames, len(nodes), 4)
    scale_nodes: np.ndarray
    scales: np.ndarray          # (frames, len(nodes), 3)

    @property
    def frames(self):
        return len(self.translations)


class SkinnedModel:
    """One character: its parts, skeleton and named clips."""

    def __init__(self, parts, nodes, order, parents, joint_nodes, inverse_bind,
                 forward):
        self.parts = tuple(parts)
        self.nodes = tuple(nodes)
        self.order = tuple(order)
        self.parents = tuple(parents)
        self.joint_nodes = tuple(joint_nodes)
        self.inverse_bind = inverse_bind
        self.forward = forward          # rest-pose facing, world XZ
        self.clips = {}

        self.rest_translation = np.array([n.translation for n in nodes])
        self.rest_rotation = np.array([n.rotation for n in nodes])
        self.rest_scale = np.array([n.scale for n in nodes])

        # Only joints and their ancestors need a world matrix each frame.
        needed = set()
        for joint in joint_nodes:
            index = joint
            while index >= 0:
                needed.add(index)
                index = parents[index]
        self.needed = tuple(sorted(needed))
        self.needed_order = tuple(i for i in order if i in needed)
        slot = {node: index for index, node in enumerate(self.needed)}
        self.joint_slots = np.array([slot[joint] for joint in joint_nodes])

        # Batch the hierarchy walk by depth: one matrix multiply per level
        # instead of one Python-level multiply per node.
        depth = [0] * len(nodes)
        for index in order:
            parent = parents[index]
            depth[index] = 0 if parent < 0 else depth[parent] + 1
        levels = []
        for level in range(max(depth, default=0) + 1):
            members = [i for i in self.needed if depth[i] == level]
            if members:
                levels.append((np.array(members),
                               np.array([parents[i] for i in members])))
        self.levels = tuple(levels)


# ---------------------------------------------------------------- loading
def load_character(directory):
    """Load base.gltf + every clips/*.json from one character directory."""
    with open(os.path.join(directory, "base.gltf"), "r", encoding="utf-8") as f:
        gltf = json.load(f)
    blob = _read_buffer(gltf, directory)

    nodes = _load_nodes(gltf)
    parents = [-1] * len(nodes)
    for index, node in enumerate(nodes):
        for child in node.children:
            parents[child] = index
    order = _topological_order(parents)

    skin = gltf["skins"][0]
    inverse_bind = _read_accessor(gltf, blob, skin["inverseBindMatrices"])
    inverse_bind = inverse_bind.reshape(-1, 4, 4).transpose(0, 2, 1)

    parts = _load_parts(gltf, blob, directory)
    model = SkinnedModel(parts, nodes, order, parents, skin["joints"],
                         inverse_bind,
                         _rest_forward(nodes, skin["joints"], parents))

    clip_dir = os.path.join(directory, "clips")
    if os.path.isdir(clip_dir):
        by_name = {node.name: index for index, node in enumerate(nodes)}
        for filename in sorted(os.listdir(clip_dir)):
            if filename.endswith(".json"):
                clip = _load_clip(os.path.join(clip_dir, filename), by_name,
                                  nodes)
                model.clips[clip.name] = clip
    return model


def _read_buffer(gltf, directory):
    uri = gltf["buffers"][0].get("uri")
    if not uri:
        raise ValueError("embedded buffers are not supported")
    with open(os.path.join(directory, uri), "rb") as handle:
        return handle.read()


def _read_accessor(gltf, blob, index):
    accessor = gltf["accessors"][index]
    view = gltf["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(COMPONENT[accessor["componentType"]]).newbyteorder("<")
    components = COMPONENTS[accessor["type"]]
    count = accessor["count"]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    item = dtype.itemsize * components
    stride = view.get("byteStride", 0)

    if stride and stride != item:
        raw = np.frombuffer(blob, np.uint8, count=stride * count,
                            offset=offset).reshape(count, stride)[:, :item]
        array = raw.copy().view(dtype).reshape(count, components)
    else:
        array = np.frombuffer(blob, dtype, count=count * components,
                              offset=offset).reshape(count, components)
    array = array.astype(np.float64)
    if accessor.get("normalized"):
        array /= float(np.iinfo(dtype).max)
    return array


def _load_nodes(gltf):
    nodes = []
    for data in gltf["nodes"]:
        if "matrix" in data:
            matrix = np.asarray(data["matrix"], np.float64).reshape(4, 4).T
            translation = matrix[:3, 3]
            scale = np.linalg.norm(matrix[:3, :3], axis=0)
            rotation = _matrix_to_quaternion(
                matrix[:3, :3] / np.maximum(scale, 1e-9))
        else:
            translation = np.asarray(data.get("translation", (0, 0, 0)), np.float64)
            rotation = np.asarray(data.get("rotation", (0, 0, 0, 1)), np.float64)
            scale = np.asarray(data.get("scale", (1, 1, 1)), np.float64)
        nodes.append(Node(
            name=data.get("name", ""),
            children=tuple(data.get("children", ())),
            translation=translation,
            rotation=rotation,
            scale=scale,
        ))
    return nodes


def _topological_order(parents):
    order = []
    for root in (i for i, parent in enumerate(parents) if parent < 0):
        stack = [root]
        while stack:
            index = stack.pop()
            order.append(index)
            stack.extend(i for i, parent in enumerate(parents) if parent == index)
    return order


def _load_parts(gltf, blob, directory):
    """Merge primitives that share a material into one skinned part."""
    groups = {}
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            groups.setdefault(primitive.get("material", 0), []).append(
                (mesh.get("name", "mesh"), primitive))

    parts = []
    for material_index, primitives in groups.items():
        material = gltf["materials"][material_index]
        albedo = _texture_uri(gltf, directory,
                             material.get("pbrMetallicRoughness", {})
                             .get("baseColorTexture"))
        normal = _texture_uri(gltf, directory, material.get("normalTexture"))

        vertices, joints, weights, indices = [], [], [], []
        base = 0
        name = primitives[0][0]
        for _, primitive in primitives:
            attributes = primitive["attributes"]
            positions = _read_accessor(gltf, blob, attributes["POSITION"])
            normals = (_read_accessor(gltf, blob, attributes["NORMAL"])
                       if "NORMAL" in attributes
                       else np.zeros_like(positions))
            uvs = (_read_accessor(gltf, blob, attributes["TEXCOORD_0"])
                   if "TEXCOORD_0" in attributes
                   else np.zeros((len(positions), 2)))
            block = np.zeros((len(positions), 8))
            block[:, 0:3] = positions
            block[:, 3:6] = normals
            block[:, 6:8] = uvs
            vertices.append(block)

            joint_block = _read_accessor(gltf, blob, attributes["JOINTS_0"])
            weight_block = _read_accessor(gltf, blob, attributes["WEIGHTS_0"])
            total = weight_block.sum(axis=1, keepdims=True)
            total[total < 1e-9] = 1.0
            joints.append(joint_block)
            weights.append(weight_block / total)

            index = _read_accessor(gltf, blob, primitive["indices"])[:, 0]
            indices.append(index.astype(np.uint32) + base)
            base += len(positions)

        parts.append(SkinnedPart(
            name=name,
            vertices=np.concatenate(vertices).astype(np.float32),
            joints=np.concatenate(joints).astype(np.float32),
            weights=np.concatenate(weights).astype(np.float32),
            indices=np.concatenate(indices),
            albedo=albedo,
            normal=normal,
        ))
    return parts


def _texture_uri(gltf, directory, texture_info):
    if texture_info is None:
        return None
    texture = gltf["textures"][texture_info["index"]]
    image = gltf["images"][texture["source"]]
    return os.path.join(directory, image["uri"])


def _rest_forward(nodes, joint_nodes, parents):
    """Facing direction from the rest pose: average toes minus hips."""
    positions = _rest_world_positions(nodes, parents)

    def average(keyword):
        points = [positions[i] for i in joint_nodes
                  if keyword.lower() in nodes[i].name.lower()]
        return np.mean(points, axis=0) if points else None

    hips = average("Hips")
    toes = average("ToeBase")
    if toes is None:
        toes = average("Toe")
    if hips is None or toes is None:
        return np.array([0.0, 0.0, 1.0])
    forward = np.array([toes[0] - hips[0], 0.0, toes[2] - hips[2]])
    length = np.linalg.norm(forward)
    return forward / length if length > 1e-9 else np.array([0.0, 0.0, 1.0])


def _rest_world_positions(nodes, parents):
    local = [math_trs(node.translation, node.rotation, node.scale)
             for node in nodes]
    order = _topological_order(parents)
    for index in order:
        parent = parents[index]
        if parent >= 0:
            local[index] = local[parent] @ local[index]
    return [matrix[:3, 3] for matrix in local]


def _load_clip(path, node_index, nodes):
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    channels = []
    for entry in data["channels"]:
        index = node_index.get(entry["node"])
        if index is None:
            continue
        values = np.asarray(entry["values"], np.float64)
        if entry["interpolation"] == "CUBICSPLINE":
            values = values.reshape(len(entry["times"]), 3, -1)[:, 1, :]
        # Strip the horizontal root motion: the hips keep their height (and
        # jumps), but the character does not slide metres away from its spot.
        if (not KEEP_ROOT_MOTION and entry["path"] == "translation"
                and nodes[index].name.lower().endswith("hips")):
            values = values.copy()
            values[:, 0] = nodes[index].translation[0]
            values[:, 2] = nodes[index].translation[2]
        channels.append(Channel(
            node=index,
            path=entry["path"],
            interpolation=entry["interpolation"],
            times=np.asarray(entry["times"], np.float64),
            values=values,
        ))
    duration = float(data["duration"])
    baked = _bake(channels, duration)
    return Clip(name=data["name"], duration=duration, fps=BAKE_FPS, **baked)


def _bake(channels, duration):
    """Sample every channel onto one dense 60 fps timeline."""
    frames = max(2, int(round(duration * BAKE_FPS)) + 1)
    times = np.minimum(np.arange(frames) / BAKE_FPS, duration)
    groups = {"translation": [], "rotation": [], "scale": []}
    for channel in channels:
        groups[channel.path].append(channel)

    baked = {}
    for path, entries in groups.items():
        nodes = np.array([entry.node for entry in entries], dtype=np.int64)
        if entries:
            values = np.stack([_sample_many(entry, times) for entry in entries],
                              axis=1).astype(np.float32)
        else:
            values = np.zeros((frames, 0, 3), np.float32)
        baked[f"{path}_nodes"] = nodes
        baked[f"{path}s"] = values
    return baked


def _sample_many(channel, times):
    """All frames at once: linear/step/slerp between the source keys."""
    keys = channel.times
    if len(keys) == 1:
        return np.repeat(channel.values[:1], len(times), axis=0)

    clamped = np.clip(times, keys[0], keys[-1])
    index = np.clip(np.searchsorted(keys, clamped, side="right") - 1,
                    0, len(keys) - 2)
    span = keys[index + 1] - keys[index]
    alpha = (clamped - keys[index]) / np.maximum(span, 1e-9)
    first = channel.values[index]
    second = channel.values[index + 1]

    if channel.interpolation == "STEP":
        return first
    if channel.path == "rotation":
        return _slerp_many(first, second, alpha)
    blend = alpha[:, None]
    return first + (second - first) * blend


def _slerp_many(first, second, alpha):
    first = first / np.maximum(np.linalg.norm(first, axis=1, keepdims=True), 1e-9)
    second = second / np.maximum(np.linalg.norm(second, axis=1, keepdims=True), 1e-9)
    dot = np.sum(first * second, axis=1)
    flip = dot < 0.0
    second = np.where(flip[:, None], -second, second)
    dot = np.abs(dot)

    straight = first + (second - first) * alpha[:, None]
    straight /= np.maximum(np.linalg.norm(straight, axis=1, keepdims=True), 1e-9)

    angle = np.arccos(np.clip(dot, -1.0, 1.0))
    sine = np.sin(angle)
    curved = (np.sin((1.0 - alpha) * angle)[:, None] / np.maximum(sine, 1e-9)[:, None]
              * first
              + np.sin(alpha * angle)[:, None] / np.maximum(sine, 1e-9)[:, None]
              * second)
    return np.where((dot > 0.9995)[:, None], straight, curved)


# ---------------------------------------------------------------- animation
def joint_matrices(model, clip, time):
    """Bone palette for one pose: world(joint) @ inverse bind."""
    world = _world_matrices(model, clip, time)
    return np.matmul(world[model.joint_slots], model.inverse_bind)


def _world_matrices(model, clip, time):
    frame = int(round(time * clip.fps))
    frame = min(max(frame, 0), clip.frames - 1)

    translation = model.rest_translation.copy()
    rotation = model.rest_rotation.copy()
    scale = model.rest_scale.copy()
    translation[clip.translation_nodes] = clip.translations[frame]
    rotation[clip.rotation_nodes] = clip.rotations[frame]
    scale[clip.scale_nodes] = clip.scales[frame]

    world = _local_matrices(translation, rotation, scale)
    for indices, parents in model.levels:
        world[indices] = world[parents] @ world[indices]
    return world


def _local_matrices(translation, rotation, scale):
    count = len(translation)
    x, y, z, w = rotation.T
    matrix = np.tile(np.identity(4), (count, 1, 1))
    matrix[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    matrix[:, 0, 1] = 2.0 * (x * y - z * w)
    matrix[:, 0, 2] = 2.0 * (x * z + y * w)
    matrix[:, 1, 0] = 2.0 * (x * y + z * w)
    matrix[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    matrix[:, 1, 2] = 2.0 * (y * z - x * w)
    matrix[:, 2, 0] = 2.0 * (x * z - y * w)
    matrix[:, 2, 1] = 2.0 * (y * z + x * w)
    matrix[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    matrix[:, :3, :3] *= scale[:, None, :]
    matrix[:, :3, 3] = translation
    return matrix


def math_trs(translation, rotation, scale):
    """Single-node T @ R @ S, row-major."""
    return _local_matrices(translation[None, :], rotation[None, :],
                           scale[None, :])[0]


def _matrix_to_quaternion(matrix):
    trace = matrix[0, 0] + matrix[1, 1] + matrix[2, 2]
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        q = np.array([(matrix[2, 1] - matrix[1, 2]) / s,
                      (matrix[0, 2] - matrix[2, 0]) / s,
                      (matrix[1, 0] - matrix[0, 1]) / s,
                      0.25 * s])
    elif matrix[0, 0] > matrix[1, 1] and matrix[0, 0] > matrix[2, 2]:
        s = np.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
        q = np.array([0.25 * s,
                      (matrix[0, 1] + matrix[1, 0]) / s,
                      (matrix[0, 2] + matrix[2, 0]) / s,
                      (matrix[2, 1] - matrix[1, 2]) / s])
    elif matrix[1, 1] > matrix[2, 2]:
        s = np.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
        q = np.array([(matrix[0, 1] + matrix[1, 0]) / s,
                      0.25 * s,
                      (matrix[1, 2] + matrix[2, 1]) / s,
                      (matrix[0, 2] - matrix[2, 0]) / s])
    else:
        s = np.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
        q = np.array([(matrix[0, 2] + matrix[2, 0]) / s,
                      (matrix[1, 2] + matrix[2, 1]) / s,
                      0.25 * s,
                      (matrix[1, 0] - matrix[0, 1]) / s])
    return q / max(np.linalg.norm(q), 1e-9)
